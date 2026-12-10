# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""FP64 GEMM: native DGEMM against emulation on integer tensor cores, accuracy against time.

* ``native``: cuBLASLt FP64 (its top heuristic algorithm).
* ``cublas-emu``: cuBLASLt's fixed-point FP64 emulation (``CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT``, eager), with a
  fixed number of retained mantissa bits (or ``dynamic``), and ``performant``: cuBLAS's own strategy, which emulates only
  when it expects a speed-up, with dynamic mantissa bits.
* ``ozaki2-int8``: the Ozaki scheme II on INT8 tensor cores (``gemmbench/ozaki.py``) with a given number of moduli.

Square problems ``n x n x n`` and two input classes: ``normal`` (N(0, 1) entries) and ``wide`` (entries
``N(0, 1) exp(4 N(0, 1))``, a dynamic range of about 2^20 within rows, as in the Ozaki-scheme literature). Errors
are measured on 256 sampled entries against exact (correctly rounded) dot products.

    python bench_fp64.py results/raw/fp64_<gpu>.jsonl [--sizes 1024,2048,...]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from gemmbench import lt, ozaki, reference
from gemmbench.timing import graph_us, machine, warm

SIZES = (512, 1024, 2048, 4096, 8192, 16384)
BITS = (23, 31, 39, 47, 55, 63, "dynamic", "performant")
MODULI = (6, 8, 10, 12, 14, 16, 18, 20)


def inputs(kind: str, n: int, seed: int):
    g = torch.Generator("cuda").manual_seed(seed)
    a = torch.randn(n, n, device="cuda", dtype=torch.float64, generator=g)
    b = torch.randn(n, n, device="cuda", dtype=torch.float64, generator=g)
    if kind == "wide":
        a *= torch.exp(4.0 * torch.randn(n, n, device="cuda", dtype=torch.float64, generator=g))
        b *= torch.exp(4.0 * torch.randn(n, n, device="cuda", dtype=torch.float64, generator=g))
    return a, b


def timed(fn, expected_us: float) -> dict:
    """Graph replays for short calls, a few event-timed calls for long ones."""
    if expected_us < 5e4:
        per = max(1, min(20, int(2e5 / max(expected_us, 1.0))))
        return graph_us(fn, per=per, reps=5, warm_s=0.1)
    torch.cuda.synchronize()
    times = []
    for _ in range(2 if expected_us < 2e6 else 1):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1e3)
    return {"us": float(np.median(times)), "us_min": min(times)}


def first_call_us(fn) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--sizes", default=",".join(map(str, SIZES)))
    p.add_argument("--kinds", default="normal,wide")
    p.add_argument("--only", default=None, help="only these cuBLAS emulation variants (e.g. performant), nothing else")
    a = p.parse_args()
    import warp as wp  # noqa: PLC0415

    wp.config.quiet = True
    wp.init()
    info = machine()
    free = torch.cuda.mem_get_info()[0]
    lt.set_workspace(min(int(0.25 * free), 4 << 30))  # room for the emulation's slices
    free = torch.cuda.mem_get_info()[0] - lt.WORKSPACE
    out = open(a.out, "a")
    t_start = time.time()
    for kind in a.kinds.split(","):
        for n in map(int, a.sizes.split(",")):
            if 3 * 8 * n * n + 50 * n * n > 0.9 * free:  # A, B, C and the Ozaki buffers (limbs, one chunk)
                print("skip", n, "(memory)")
                continue
            A, B = inputs(kind, n, n)
            rows, cols = reference.sample_indices(n, n, 256, seed=n)
            exact, scale = reference.exact_entries(A.cpu().numpy(), B.cpu().numpy(), rows, cols)
            C = torch.empty(n, n, device="cuda", dtype=torch.float64)
            base = {**info, "kind": kind, "n": n, "flop": 2 * n**3}

            def record(impl, variant, fn, extra=None):
                try:
                    first = first_call_us(fn)
                    t = timed(fn, first)
                    C.zero_()
                    fn()
                    torch.cuda.synchronize()
                    e = reference.errors(C.cpu().numpy(), exact, scale, rows, cols)
                    rec = {**base, "impl": impl, "variant": variant, **t, **e, **(extra or {})}
                except Exception as exc:  # noqa: BLE001
                    rec = {**base, "impl": impl, "variant": variant, "error": repr(exc)[:300]}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(kind, n, impl, variant, {k: rec.get(k) for k in ("us", "err_scaled_max", "error")},
                      f"[{time.time() - t_start:.0f}s]", flush=True)
                return rec

            native = lt.LtGemm(A, B, C)
            warm(native.run, 0.2 if n <= 4096 else 0.0)
            if not a.only:
                record("native", "fp64", native.run)
            for bits in (a.only.split(",") if a.only else BITS):
                try:
                    g = lt.LtGemm(A, B, C, compute=lt.C_64F_EMU, emulation=bits)
                except Exception as exc:  # noqa: BLE001
                    out.write(json.dumps({**base, "impl": "cublas-emu", "variant": str(bits), "error": repr(exc)[:300]}) + "\n")
                    continue
                g.run()
                torch.cuda.synchronize()
                retained = g.retained_bits()
                record("cublas-emu", str(bits), g.run, {"retained_bits": retained})
            for moduli in ([] if a.only else MODULI):
                oz = ozaki.OzakiGemm(A, B, C, moduli)
                oz.run()
                torch.cuda.synchronize()
                record("ozaki2-int8", str(moduli), oz.run, oz.describe())
                del oz
                torch.cuda.empty_cache()
            del A, B, C
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
