# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""GEMMs of RL-sized networks: cuBLASLt against CUTLASS (CuTe DSL), per precision.

For every problem (batch rows M, a layer K -> N, and the three GEMMs of a linear layer: forward ``Y = X W``, input
gradient ``dX = dY W^T``, weight gradient ``dW = X^T dY``) and precision, it times:

* cuBLASLt: its top heuristic algorithm (what a plain call runs) and the best of all heuristic candidates (autotuned);
* CUTLASS: the best of the tensor-core tile configurations (BF16 / FP16), of the sm_120 kernel on sm_120 GPUs, or of
  the SIMT tile configurations (FP32);
* for FP32 inputs also cuBLASLt TF32 and BF16x9 (FP32 emulated with three BF16 terms).

Every method starts from the same FP32 operands (16-bit methods from rounded copies, conversion not timed) and is
checked against the exact product: ``err`` is ``max |C - X W| / (|X| |W|)`` over all entries, ``err_fro`` the
Frobenius-norm error relative to ``X W`` (which rejects empty or partial results).

    python bench_rl.py results/raw/rl_<gpu>.jsonl [--quick]
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from gemmbench import cutlass_impl, lt
from gemmbench.timing import graph_us, machine, warm

BATCH = (256, 1024, 4096, 16384, 65536)
LAYERS = ((64, 256), (256, 256), (512, 512), (1024, 1024), (256, 16))
ROLES = ("fwd", "dX", "dW")
PRECISIONS = ("bf16", "fp16", "fp32")
DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def problem(role, M, K, N, gen):
    """Operands (fp32) and transposes of one GEMM of a linear layer K -> N over M rows."""
    X = torch.randn(M, K, device="cuda", generator=gen)
    W = torch.randn(K, N, device="cuda", generator=gen) / K**0.5
    dY = torch.randn(M, N, device="cuda", generator=gen)
    if role == "fwd":
        return X, W, False, False, (M, N)
    if role == "dX":
        return dY, W, False, True, (M, K)
    return X, dY, True, False, (K, N)


def other_gpu_processes() -> int:
    """Compute processes of other programs on this GPU (-1 if nvidia-smi cannot tell, e.g. on a MIG slice)."""
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=10).stdout
        pids = [int(x) for x in out.split() if x.strip().isdigit()]
        return len([q for q in pids if q != os.getpid()])
    except Exception:  # noqa: BLE001
        return -1


def error(c, exact, scale):
    """Max error relative to (|A| |B|), and the Frobenius-norm error relative to the exact product: the first is the
    usual GEMM error measure, the second catches empty or partial results (an all-zero C scores 1)."""
    diff = c.double() - exact
    return float((diff.abs() / scale.clamp_min(1e-300)).max()), float(diff.norm() / exact.norm().clamp_min(1e-300))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--quick", action="store_true", help="a few problems only")
    p.add_argument("--precisions", default=",".join(PRECISIONS))
    p.add_argument("--backends", default=None, help="only these CUTLASS backends (and no cuBLASLt), e.g. sm120")
    p.add_argument("--static", action="store_true", help="compile CUTLASS kernels per problem shape")
    p.add_argument("--large-only", action="store_true", help="only problems with M N K >= 2^31")
    a = p.parse_args()
    import warp as wp  # noqa: PLC0415

    wp.config.quiet = True
    wp.init()
    info = machine()
    sm120 = torch.cuda.get_device_capability() >= (12, 0)
    gen = torch.Generator("cuda").manual_seed(0)
    out = open(a.out, "a")
    batches, layers = (BATCH[1::2], LAYERS[1:3]) if a.quick else (BATCH, LAYERS)
    t_start = time.time()
    for prec in a.precisions.split(","):
        dt = DT[prec]
        for M in batches:
            for K, N in layers:
                for role in ROLES:
                    if a.large_only and M * K * N < 2**31:
                        continue
                    A32, B32, ta, tb, cshape = problem(role, M, K, N, gen)
                    Ad, Bd = (A32.t() if ta else A32).double(), (B32.t() if tb else B32).double()
                    exact, scale = Ad @ Bd, Ad.abs() @ Bd.abs()
                    A, B = A32.to(dt).contiguous(), B32.to(dt).contiguous()
                    C = torch.zeros(cshape, device="cuda", dtype=dt)
                    m_, n_ = cshape
                    k_ = A.shape[0] if ta else A.shape[1]
                    base = {**info, "precision": prec, "role": role, "M": M, "K": K, "N": N, "m": m_, "n": n_,
                            "k": k_, "flop": 2 * m_ * n_ * k_}
                    recs = []
                    methods = []  # (impl, variant, runner factory)
                    computes = [] if a.backends else [("cublaslt", None)]
                    if prec == "fp32" and not a.backends:
                        computes += [("cublaslt-tf32", lt.C_32F_TF32), ("cublaslt-bf16x9", lt.C_32F_BF16X9)]
                    for impl, compute in computes:
                        try:
                            g = lt.LtGemm(A, B, C, trans_a=ta, trans_b=tb, compute=compute)
                        except Exception as exc:  # noqa: BLE001
                            recs.append({"impl": impl, "error": repr(exc)[:200]})
                            continue
                        for i in range(len(g.algos)):
                            methods.append((impl, i, (lambda g=g, i=i: g.run(i))))
                    backends = ["sgemm"] if prec == "fp32" else ["tensorop"] + (["sm120"] if sm120 else [])
                    if a.backends:
                        backends = [x for x in backends if x in a.backends.split(",")]
                    if not backends and not computes:
                        continue
                    for backend in backends:
                        for cfg in cutlass_impl.configs(backend):
                            try:
                                cg = cutlass_impl.CutlassGemm(A, B, C, ta, tb, backend, cfg, static=a.static)
                            except Exception as exc:  # noqa: BLE001
                                recs.append({"impl": f"cutlass-{backend}", "variant": str(cfg), "error": repr(exc)[:200]})
                                continue
                            methods.append((f"cutlass-{backend}", str(cfg), cg.run))
                    others_before = other_gpu_processes()
                    warm(methods[0][2], 0.3)
                    for impl, variant, fn in methods:
                        C.zero_()
                        fn()
                        torch.cuda.synchronize()
                        e, e_fro = error(C, exact, scale)
                        t = graph_us(fn, per=20, reps=5, warm_s=0.05)
                        recs.append({"impl": impl, "variant": variant, **t, "err": e, "err_fro": e_fro})
                    others = max(others_before, other_gpu_processes())
                    for r in recs:
                        out.write(json.dumps({**base, **r, "other_gpu_processes": others}) + "\n")
                    out.flush()
                    best = {}
                    for r in recs:
                        if "us" in r and r["err_fro"] < (0.02 if prec != "fp32" else 1e-3):
                            best[r["impl"]] = min(best.get(r["impl"], 1e18), r["us"])
                    print(prec, role, M, K, N, {k: round(v, 1) for k, v in best.items()},
                          f"[{time.time() - t_start:.0f}s]", flush=True)
                    del exact, scale, Ad, Bd
    print("cutlass compiles", cutlass_impl.stats)


if __name__ == "__main__":
    main()
