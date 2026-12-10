# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Render the GEMM backend report (HTML with inline SVG charts) from ``results/summary.json``.

    python make_report.py results/summary.json results/report.html
"""

from __future__ import annotations

import collections
import html
import json
import math
import sys

import charts

CPU_NAMES = {"Intel64 Family 6 Model 151 Stepping 2, GenuineIntel": "Intel Core i9-12900K"}
GPU_ORDER = ["RTX 4090", "L40", "L4", "RTX PRO 6000 (1/4 MIG)"]
ROLE_CLS = {"fwd": "s1", "dX": "s2", "dW": "s3"}
ROLE_NAME = {"fwd": "forward Y = X W", "dX": "input gradient dX = dY Wᵀ", "dW": "weight gradient dW = Xᵀ dY"}


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def us(v):
    return f"{v:.1f} µs" if v < 1000 else f"{v / 1000:.2f} ms"


def pct(x):
    return f"{100 * x:.1f}%"


def table(head, rows, num_from=1):
    h = "".join(f'<th class="{"num" if i >= num_from else ""}">{c}</th>' for i, c in enumerate(head))
    b = "".join("<tr>" + "".join(f'<td class="{"num" if i >= num_from else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
                for r in rows)
    return f'<div class="tablewrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def main() -> None:
    s = json.load(open(sys.argv[1]))
    gpus = [g for g in GPU_ORDER if g in s["machines"]]
    P = s["rl_problems"]

    # -- machines --------------------------------------------------------------------------------------------------
    mrows = []
    for g in gpus:
        m = s["machines"][g]
        cpu = CPU_NAMES.get(m["cpu"], m["cpu"])
        mrows.append([g, html.escape(cpu), m["os"], f"sm_{m['sm']}", str(m["sms"]), f"{m['gpu_mem_gb']:.0f} GB",
                      str(m["cpus"])])
    machines = table(["GPU", "CPU", "OS", "Arch", "SMs", "GPU memory", "CPU threads"], mrows, num_from=3)

    # -- RL: CUTLASS / autotuned cuBLASLt per problem ------------------------------------------------------------------
    rl_panels = []
    for g in gpus:
        series = []
        for role in ("fwd", "dX", "dW"):
            pts = []
            for p in P:
                if p["gpu"] == g and p["precision"] == "bf16" and p["role"] == role and p["cutlass"]:
                    r = p["cutlass"] / p["lt_best"]
                    tip = (f"{g} · BF16 {role} · M={p['M']:,} K={p['K']} N={p['N']}\n"
                           f"CUTLASS {us(p['cutlass'])} ({p['cutlass_impl'].replace('cutlass-', '')} {p['cutlass_config']})\n"
                           f"cuBLASLt autotuned {us(p['lt_best'])} · default {us(p['lt_default'])}\nratio {r:.2f}×")
                    pts.append((p["flop"], r, tip))
            series.append({"name": role, "cls": ROLE_CLS[role], "points": pts})
        rl_panels.append(charts.panel(g, series, "GEMM work (FLOP)", "CUTLASS ÷ cuBLASLt time", hline=1.0,
                                      ylim=(0.4, 16), yticks=[0.5, 1, 2, 4, 8, 16]))
    rl_legend = charts.legend([(ROLE_NAME[r], ROLE_CLS[r], "circle") for r in ("fwd", "dX", "dW")])

    # -- RL policy table ---------------------------------------------------------------------------------------------
    prow = []
    rule_rows = []
    for g in gpus:
        for prec in ("bf16", "fp16", "fp32"):
            ps = [p for p in P if p["gpu"] == g and p["precision"] == prec and p["cutlass"]]
            if not ps:
                continue
            tot_def = sum(p["lt_default"] for p in ps)
            tot_at = sum(p["lt_best"] for p in ps)
            oracle = sum(min(p["lt_best"], p["cutlass"]) for p in ps)
            rule = sum(min(p["lt_best"], p["cutlass"]) if (p["flop"] / 2 >= 2**31 and p["role"] != "dW") else p["lt_best"]
                       for p in ps)
            small = [p for p in ps if p["flop"] < 2e8]
            prow.append([g, prec.upper(), str(len(ps)), pct(1 - tot_at / tot_def),
                         f"{gmean([p['cutlass'] / p['lt_best'] for p in small]):.2f}×",
                         f"{gmean([p['cutlass'] / p['lt_best'] for p in ps if p['role'] == 'dW']):.2f}×",
                         f"{sum(p['cutlass'] < 0.95 * p['lt_best'] for p in ps)}",
                         pct(1 - oracle / tot_at), pct(1 - rule / tot_at)])
    policy = table(["GPU", "Precision", "Problems", "Autotuning saves", "CUTLASS on small problems",
                    "CUTLASS on dW", "CUTLASS ≥5% faster", "CUTLASS saves (oracle)", "CUTLASS saves (rule)"], prow, num_from=2)

    # -- RL precision Pareto -----------------------------------------------------------------------------------------
    def precision_panel(g, M, K, N, role):
        pts_lt, pts_cl, labels_lt, labels_cl = [], [], [], []
        all_pts = []
        for p in P:
            if p["gpu"] == g and (p["M"], p["K"], p["N"], p["role"]) == (M, K, N, role):
                name = p["precision"].upper()
                if p["precision"] == "fp32":
                    pts_lt.append((p["lt_best"], max(p["lt_default_err"], 1e-9), f"FP32 cuBLASLt {us(p['lt_best'])}, err {p['lt_default_err']:.1e}"))
                    labels_lt.append((p["lt_best"], max(p["lt_default_err"], 1e-9), "FP32, BF16×9"))
                    for key, lab in (("cublaslt-tf32", "TF32"), ("cublaslt-bf16x9", "BF16×9")):
                        if key in p:
                            e = max(p[key]["err"], 1e-9)
                            pts_lt.append((p[key]["us"], e, f"{lab} cuBLASLt {us(p[key]['us'])}, err {e:.1e}"))
                            if lab == "TF32":
                                labels_lt.append((p[key]["us"], e, lab))
                else:
                    pts_lt.append((p["lt_best"], p["lt_default_err"], f"{name} cuBLASLt {us(p['lt_best'])}, err {p['lt_default_err']:.1e}"))
                    labels_lt.append((p["lt_best"], p["lt_default_err"], name))
                if p["cutlass"]:
                    e = max(p["cutlass_err"], 1e-9)
                    pts_cl.append((p["cutlass"], e, f"{name} CUTLASS {us(p['cutlass'])}, err {e:.1e}"))
        all_pts = [(x, y) for x, y, _ in pts_lt + pts_cl]
        order = sorted(all_pts)
        front, best = [], float("inf")
        for x, y in order:
            if y < best:
                front.append((x, y))
                best = y
        series = [
            {"name": "cuBLASLt", "cls": "s1", "points": pts_lt, "labels": labels_lt, "front": front},
            {"name": "CUTLASS", "cls": "s2", "points": pts_cl, "shape": "square"},
        ]
        return charts.panel(g, series, "time (µs)", "max error ÷ (|X||W|)", ylim=(3e-9, 0.05))

    prec_panels = [precision_panel(g, 16384, 1024, 1024, "fwd") for g in gpus]
    prec_legend = charts.legend([("cuBLASLt (autotuned)", "s1", "circle"), ("CUTLASS (best tile)", "s2", "square"),
                                 ("Pareto front", "", "front")])

    # -- FP64 Pareto ---------------------------------------------------------------------------------------------------
    F = s["fp64"]

    def fp64_panel(g, kind, n):
        rec = next((f for f in F if f["gpu"] == g and f["kind"] == kind and f["n"] == n), None)
        if rec is None:
            return ""
        series = []
        front = sorted((p["us"] / 1e3, max(p["err"], 1e-18)) for p in rec["points"] if p.get("pareto"))
        for impl, cls, shape, lab in (("native", "s3", "diamond", "native"), ("cublas-emu", "s1", "circle", "bits"),
                                      ("ozaki2-int8", "s2", "square", "moduli")):
            pts, labels = [], []
            for p in rec["points"]:
                if p["impl"] != impl:
                    continue
                e = max(p["err"], 1e-18)
                v = p["variant"]
                desc = {"native": "native FP64", "cublas-emu": f"cuBLAS emulation, {v} bits"
                        + (f" (retained {p['bits']})" if v == "dynamic" and p.get("bits") else ""),
                        "ozaki2-int8": f"Ozaki-II INT8, {v} moduli"}[impl]
                pts.append((p["us"] / 1e3, e, f"{g} · {kind} inputs · n={n:,}\n{desc}\n{us(p['us'])}, max error {e:.1e}"))
                if impl != "native" and v in ("31", "47", "55", "dynamic", "8", "12", "16"):
                    labels.append((p["us"] / 1e3, e, v))
            series.append({"name": impl, "cls": cls, "points": pts, "shape": shape, "line": impl != "native",
                           "labels": labels})
        series[0]["front"] = front
        return charts.panel(f"{g} · n = {n:,}", series, "time (ms)", "max error ÷ (|A||B|)", ylim=(1e-18, 1),
                            yticks=[1e-18, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1])

    def largest(g):
        ns = [f["n"] for f in F if f["gpu"] == g]
        return 8192 if 8192 in ns else max(ns)

    fp64_normal = [fp64_panel(g, "normal", largest(g)) for g in gpus]
    fp64_wide = [fp64_panel(g, "wide", largest(g)) for g in gpus]
    fp64_legend = charts.legend([("native FP64", "s3", "diamond"), ("cuBLAS fixed-point emulation (retained bits)", "s1", "circle"),
                                 ("Ozaki-II on INT8 (moduli)", "s2", "square"), ("Pareto front", "", "front")])

    # speedups at FP64 accuracy
    srows = []
    for g in gpus:
        for kind in ("normal", "wide"):
            for f in sorted((f for f in F if f["gpu"] == g and f["kind"] == kind), key=lambda f: f["n"]):
                b = f["best_at_fp64"]
                ce, oz, pf = b.get("cublas-emu"), b.get("ozaki2-int8"), b.get("performant")
                srows.append([g, kind, f"{f['n']:,}", us(f["native_us"]), f"{f['native_err']:.1e}",
                              f"{pf['speedup']:.1f}×" if pf else "–",
                              f"{ce['speedup']:.1f}× <span class='dim'>{ce['variant']}</span>" if ce else "–",
                              f"{oz['speedup']:.1f}× <span class='dim'>{oz['variant']}</span>" if oz else "–"])
    speed = table(["GPU", "Inputs", "n", "Native FP64", "Native error", "cuBLAS automatic", "cuBLAS, best bits",
                   "Ozaki-II, best moduli"], srows, num_from=2)

    # -- numbers quoted in the prose -----------------------------------------------------------------------------------
    def rng(vals, fmt="{:.2f}×"):
        vals = [v for v in vals if v == v]
        return (fmt.format(min(vals)) + "–" + fmt.format(max(vals))) if vals else "–"

    autotune, small, rule_hi, dws = [], [], [], []
    for g in gpus:
        for prec in ("bf16", "fp16", "fp32"):
            ps = [p for p in P if p["gpu"] == g and p["precision"] == prec and p["cutlass"]]
            if not ps:
                continue
            tot_at = sum(p["lt_best"] for p in ps)
            autotune.append(100 * (1 - tot_at / sum(p["lt_default"] for p in ps)))
            small.append(gmean([p["cutlass"] / p["lt_best"] for p in ps if p["flop"] < 2e8]))
            dws.append(gmean([p["cutlass"] / p["lt_best"] for p in ps if p["role"] == "dW"]))
            rule = sum(min(p["lt_best"], p["cutlass"]) if (p["flop"] / 2 >= 2**31 and p["role"] != "dW") else p["lt_best"]
                       for p in ps)
            if 1 - rule / tot_at >= 0.02:
                rule_hi.append(100 * (1 - rule / tot_at))

    def perf(kind, nmin, nmax=10**9):
        return [f["best_at_fp64"]["performant"]["speedup"] for f in F if f["kind"] == kind and nmin <= f["n"] <= nmax
                and "performant" in f["best_at_fp64"]]

    oz = [f["best_at_fp64"]["ozaki2-int8"]["speedup"] for f in F if f["n"] >= 4096 and f["kind"] == "normal"
          and "ozaki2-int8" in f["best_at_fp64"]]
    sm120 = s.get("sm120_static")
    tokens = {
        "AUTOTUNE_RANGE": rng(autotune, "{:.0f}%"), "SMALL_RANGE": rng(small), "DW_RANGE": rng(dws),
        "RULE_RANGE": rng(rule_hi, "{:.0f}%"), "PERF_NORMAL": rng(perf("normal", 1024), "{:.1f}×"),
        "PERF_WIDE": rng(perf("wide", 4096), "{:.1f}×"), "PERF_WIDE8K": rng(perf("wide", 8192), "{:.1f}×"),
        "PERF_512": rng(perf("normal", 512, 512) + perf("wide", 512, 512), "{:.1f}×"), "OZAKI_RANGE": rng(oz, "{:.1f}×"),
        "SM120_TEXT": sm120 or "was not faster than the Ampere-style kernel.",
    }
    import report_text  # noqa: PLC0415

    page = TEMPLATE
    for key, val in report_text.TEXT.items():
        for tk, tv in tokens.items():
            val = val.replace("{" + tk + "}", tv)
        page = page.replace("{{" + key + "}}", val)
    for key, val in {
        "MACHINES": machines, "RL_PANELS": "".join(f'<figure class="panel">{p}</figure>' for p in rl_panels),
        "RL_LEGEND": rl_legend, "POLICY": policy, "PREC_PANELS": "".join(f'<figure class="panel">{p}</figure>' for p in prec_panels),
        "PREC_LEGEND": prec_legend, "FP64_NORMAL": "".join(f'<figure class="panel">{p}</figure>' for p in fp64_normal),
        "FP64_WIDE": "".join(f'<figure class="panel">{p}</figure>' for p in fp64_wide), "FP64_LEGEND": fp64_legend,
        "SPEED": speed,
    }.items():
        page = page.replace("{{" + key + "}}", val)
    open(sys.argv[2], "w", encoding="utf-8").write(page)
    print("wrote", sys.argv[2], len(page) // 1024, "KB")


TEMPLATE = open(__file__.replace("make_report.py", "report_template.html"), encoding="utf-8").read()

if __name__ == "__main__":
    main()
