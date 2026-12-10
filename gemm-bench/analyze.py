# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Reduce the raw benchmark records to the summaries the report shows.

    python analyze.py results/raw results/summary.json
"""

from __future__ import annotations

import collections
import glob
import json
import math
import os
import sys

VALID = {"bf16": 0.02, "fp16": 0.02, "fp32": 1e-5}  # Frobenius-norm error (relative to the exact product) of a correct result
SHORT = {
    "NVIDIA GeForce RTX 4090": "RTX 4090",
    "NVIDIA L40": "L40",
    "NVIDIA L4": "L4",
    "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb": "RTX PRO 6000 (1/4 MIG)",
}


def load(pattern):
    recs = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            recs += [json.loads(line) for line in f if line.strip()]
    return recs


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def rl_summary(recs):
    groups = collections.defaultdict(list)
    for r in recs:
        if "us" not in r:
            continue
        groups[(r["gpu"], r["precision"], r["role"], r["M"], r["K"], r["N"])].append(r)
    problems = []
    for (gpu, prec, role, M, K, N), rs in groups.items():
        ok = [r for r in rs if r.get("err_fro", 1.0) <= VALID[prec]]
        lt_all = [r for r in ok if r["impl"] == "cublaslt"]
        if not lt_all:
            continue
        default = next((r for r in lt_all if r["variant"] == 0), None)
        if default is None:
            continue
        lt_best = min(lt_all, key=lambda r: r["us"])
        cl = [r for r in ok if r["impl"].startswith("cutlass")]
        cl_best = min(cl, key=lambda r: r["us"]) if cl else None
        extra = {}
        for impl in ("cublaslt-tf32", "cublaslt-bf16x9"):
            xs = [r for r in rs if r["impl"] == impl and "us" in r]
            if xs:
                b = min(xs, key=lambda r: r["us"])
                extra[impl] = {"us": b["us"], "err": b["err"]}
        problems.append({
            "gpu": SHORT.get(gpu, gpu), "precision": prec, "role": role, "M": M, "K": K, "N": N,
            "flop": rs[0]["flop"], "lt_default": default["us"], "lt_default_err": default["err"],
            "lt_best": lt_best["us"], "lt_best_index": lt_best["variant"], "lt_candidates": len(lt_all),
            "cutlass": cl_best["us"] if cl_best else None, "cutlass_impl": cl_best["impl"] if cl_best else None,
            "cutlass_config": cl_best["variant"] if cl_best else None, "cutlass_err": cl_best["err"] if cl_best else None,
            **{k: v for k, v in extra.items()},
        })
    return problems


def rl_policies(problems):
    """Geometric-mean time of selection policies relative to cuBLASLt's default, per GPU and precision."""
    out = collections.defaultdict(dict)
    by = collections.defaultdict(list)
    for p in problems:
        if p["cutlass"] is not None:
            by[(p["gpu"], p["precision"])].append(p)
    for (gpu, prec), ps in by.items():
        d = [p["lt_default"] for p in ps]
        res = {
            "problems": len(ps),
            "lt_autotuned": gmean([p["lt_best"] / p["lt_default"] for p in ps]),
            "cutlass_only": gmean([p["cutlass"] / p["lt_default"] for p in ps]),
            "both_autotuned": gmean([min(p["lt_best"], p["cutlass"]) / p["lt_default"] for p in ps]),
            "cutlass_wins_vs_default": sum(p["cutlass"] < 0.95 * p["lt_default"] for p in ps),
            "cutlass_wins_vs_autotuned": sum(p["cutlass"] < 0.95 * p["lt_best"] for p in ps),
            "cutlass_loses_2x": sum(p["cutlass"] > 2 * p["lt_best"] for p in ps),
            "saved_us_vs_autotuned": sum(p["lt_best"] - min(p["lt_best"], p["cutlass"]) for p in ps),
            "total_us_autotuned": sum(p["lt_best"] for p in ps),
            "total_us_default": sum(d),
        }
        for role in ("fwd", "dX", "dW"):
            rp = [p for p in ps if p["role"] == role]
            res[f"cutlass_vs_autotuned_{role}"] = gmean([p["cutlass"] / p["lt_best"] for p in rp])
            res[f"cutlass_vs_default_{role}"] = gmean([p["cutlass"] / p["lt_default"] for p in rp])
            small = [p for p in rp if p["flop"] < 2e8]
            res[f"cutlass_vs_autotuned_{role}_small"] = gmean([p["cutlass"] / p["lt_best"] for p in small])
        out[gpu][prec] = res
    return out


def pareto(points):
    """Indices of the points on the lower-left front of (us, err)."""
    order = sorted(range(len(points)), key=lambda i: (points[i][0], points[i][1]))
    front, best = [], float("inf")
    for i in order:
        if points[i][1] < best:
            front.append(i)
            best = points[i][1]
    return front


def fp64_summary(recs):
    groups = collections.defaultdict(list)
    for r in recs:
        if "us" in r and math.isfinite(r.get("err_scaled_max", float("inf"))):
            groups[(r["gpu"], r["kind"], r["n"])].append(r)
    out = []
    for (gpu, kind, n), rs in groups.items():
        native = next((r for r in rs if r["impl"] == "native"), None)
        if native is None:
            continue
        pts = []
        for r in rs:
            emulated = r["impl"] != "native" and not (r["impl"] == "cublas-emu" and r.get("retained_bits", 0) < 0)
            pts.append({"impl": r["impl"] if (emulated or r["impl"] == "native") else "cublas-emu (native fallback)",
                        "variant": r["variant"], "us": r["us"], "err": r["err_scaled_max"],
                        "err_med": r["err_scaled_med"], "bits": r.get("retained_bits"), "moduli": r.get("moduli")})
        front = pareto([(p["us"], p["err"]) for p in pts])
        for i in front:
            pts[i]["pareto"] = True
        tol = native["err_scaled_max"]
        best = {}
        perf = next((p for p in pts if p["variant"] == "performant"), None)
        if perf is not None:
            best["performant"] = {"us": perf["us"], "variant": "auto", "err": perf["err"], "speedup": native["us"] / perf["us"]}
        for impl in ("cublas-emu", "ozaki2-int8"):
            cand = [p for p in pts if p["impl"] == impl and p["err"] <= tol and p["variant"] != "performant"]
            if cand:
                b = min(cand, key=lambda p: p["us"])
                best[impl] = {"us": b["us"], "variant": b["variant"], "err": b["err"], "speedup": native["us"] / b["us"]}
        out.append({"gpu": SHORT.get(gpu, gpu), "kind": kind, "n": n, "native_us": native["us"],
                    "native_err": native["err_scaled_max"], "points": pts, "best_at_fp64": best})
    return out


def sm120_text(recs):
    """How the sm_120 TMA kernel (compiled per shape) compares with the Ampere-style kernel on large problems."""
    best = collections.defaultdict(dict)
    for r in recs:
        if "us" in r and r.get("err_fro", 1) < 0.02 and r["impl"].startswith("cutlass") and r["M"] * r["K"] * r["N"] >= 2**31:
            k = (r["gpu"], r["precision"], r["role"], r["M"], r["K"], r["N"])
            best[k][r["impl"]] = min(best[k].get(r["impl"], 1e18), r["us"])
        if "us" in r and r["impl"] == "cublaslt" and r.get("err_fro", 1) < 0.02 and r["M"] * r["K"] * r["N"] >= 2**31:
            k = (r["gpu"], r["precision"], r["role"], r["M"], r["K"], r["N"])
            best[k]["cublaslt"] = min(best[k].get("cublaslt", 1e18), r["us"])
    both = [b for b in best.values() if "cutlass-sm120" in b and "cutlass-tensorop" in b]
    if not both:
        return None
    ratios = [b["cutlass-sm120"] / b["cutlass-tensorop"] for b in both]
    vs_lt = [b["cutlass-sm120"] / b["cublaslt"] for b in both if "cublaslt" in b]
    fastest = sum(b["cutlass-sm120"] < min(b.get("cublaslt", 1e18), b["cutlass-tensorop"]) for b in both)
    return (f"took {gmean(ratios):.2f}× the time of the Ampere-style tensor-core kernel in geometric mean over the "
            f"{len(ratios)} large problems ({min(ratios):.2f}–{max(ratios):.2f}×) and {min(vs_lt):.2f}–{max(vs_lt):.2f}× "
            "the time of autotuned cuBLASLt; " + (f"it was the fastest kernel on {fastest} of them." if fastest
                                                    else "it was not the fastest kernel on any of them."))


def machines(paths):
    out = {}
    for path in paths:
        d = json.load(open(path))
        m = d["machine"]
        out[SHORT.get(m["gpu"], m["gpu"])] = {**m, "lt": d.get("lt"), "emulation": d.get("emulation")}
    return out


def main() -> None:
    raw, dst = sys.argv[1], sys.argv[2]
    rl = rl_summary(load(os.path.join(raw, "*_rl.jsonl")) + load(os.path.join(raw, "*_rl_sm120.jsonl")))
    summary = {
        "machines": machines(sorted(glob.glob(os.path.join(raw, "*_check.json")))),
        "rl_problems": rl,
        "rl_policies": rl_policies(rl),
        "fp64": fp64_summary(load(os.path.join(raw, "*_fp64.jsonl")) + load(os.path.join(raw, "*_fp64_perf.jsonl"))),
    }
    summary["sm120_static"] = sm120_text(load(os.path.join(raw, "*_rl.jsonl")) + load(os.path.join(raw, "*_rl_sm120.jsonl")))
    json.dump(summary, open(dst, "w"), indent=1)
    for gpu, precs in summary["rl_policies"].items():
        for prec, r in precs.items():
            print(gpu, prec, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for f in summary["fp64"]:
        print(f["gpu"], f["kind"], f["n"], round(f["native_us"] / 1e3, 2), "ms",
              {k: (round(v["speedup"], 1), v["variant"]) for k, v in f["best_at_fp64"].items()})


if __name__ == "__main__":
    main()
