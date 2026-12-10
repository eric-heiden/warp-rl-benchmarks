# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Check every implementation and configuration on this GPU against PyTorch, and report what is supported.

    python check_impls.py [out.json]
"""

from __future__ import annotations

import json
import sys
import traceback

import torch

from gemmbench import cutlass_impl, lt, ozaki
from gemmbench.timing import machine


def ref(a, b, ta, tb):
    A = (a.t() if ta else a).double()
    B = (b.t() if tb else b).double()
    return A @ B


def err(c, r, a, b, ta, tb):
    A = (a.t() if ta else a).double().abs()
    B = (b.t() if tb else b).double().abs()
    return float(((c.double() - r).abs() / (A @ B).clamp_min(1e-30)).max())


def main() -> None:
    import warp as wp  # noqa: PLC0415

    wp.config.quiet = True
    wp.init()
    sm = torch.cuda.get_device_capability()
    out = {"machine": machine(), "cutlass": {}, "lt": {}, "emulation": {}}
    m, n, k = 384, 320, 256
    torch.manual_seed(0)
    roles = {"NN": (False, False), "NT": (False, True), "TN": (True, False)}
    backends = [("tensorop", torch.bfloat16), ("tensorop", torch.float16), ("sgemm", torch.float32)]
    if sm >= (12, 0):
        backends.append(("sm120", torch.bfloat16))
    for backend, dt in backends:
        for cfg in cutlass_impl.configs(backend):
            ok = []
            for role, (ta, tb) in roles.items():
                a = torch.randn((k, m) if ta else (m, k), device="cuda").to(dt)
                b = torch.randn((n, k) if tb else (k, n), device="cuda").to(dt)
                c = torch.zeros(m, n, device="cuda", dtype=dt)
                try:
                    g = cutlass_impl.CutlassGemm(a, b, c, ta, tb, backend, cfg)
                    g.run()
                    torch.cuda.synchronize()
                    e = err(c, ref(a, b, ta, tb), a, b, ta, tb)
                    ok.append((role, e < (1e-2 if dt != torch.float32 else 1e-5), e))
                except Exception as exc:  # noqa: BLE001
                    ok.append((role, False, repr(exc)[:200]))
            key = f"{backend}/{str(dt).split('.')[-1]}/{cfg}"
            out["cutlass"][key] = ok
            print(key, [(r, p) for r, p, _ in ok], flush=True)
    for name, dt, compute in (
        ("bf16", torch.bfloat16, None), ("fp16", torch.float16, None), ("fp32", torch.float32, None),
        ("tf32", torch.float32, lt.C_32F_TF32), ("bf16x9", torch.float32, lt.C_32F_BF16X9),
        ("fp64", torch.float64, None),
    ):
        a = torch.randn(m, k, device="cuda", dtype=dt)
        b = torch.randn(k, n, device="cuda", dtype=dt)
        c = torch.zeros(m, n, device="cuda", dtype=dt)
        try:
            g = lt.LtGemm(a, b, c, compute=compute)
            g.run()
            torch.cuda.synchronize()
            out["lt"][name] = {"ok": True, "candidates": len(g.algos), "err": err(c, ref(a, b, 0, 0), a, b, 0, 0)}
        except Exception as exc:  # noqa: BLE001
            out["lt"][name] = {"ok": False, "error": repr(exc)[:200]}
        print("lt", name, out["lt"][name], flush=True)
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float64)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float64)
    for emu in ("dynamic", 23, 31, 39, 47, 55, 63):
        c = torch.zeros(1024, 1024, device="cuda", dtype=torch.float64)
        try:
            g = lt.LtGemm(a, b, c, compute=lt.C_64F_EMU, emulation=emu)
            g.run()
            torch.cuda.synchronize()
            out["emulation"][str(emu)] = {"ok": True, "bits": g.retained_bits(), "err": err(c, ref(a, b, 0, 0), a, b, 0, 0)}
        except Exception as exc:  # noqa: BLE001
            out["emulation"][str(emu)] = {"ok": False, "error": repr(exc)[:300]}
        print("emu", emu, out["emulation"][str(emu)], flush=True)
    try:
        out["ozaki"] = {str(nm): ozaki.self_test(256, 1024, nm) for nm in (8, 12, 16)}
    except Exception:  # noqa: BLE001
        out["ozaki"] = traceback.format_exc()[-500:]
    print("ozaki", out["ozaki"])
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
