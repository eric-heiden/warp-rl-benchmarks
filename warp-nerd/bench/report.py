"""Generate results/report.html from results/sweep.jsonl (+ static profile / micro-benchmark numbers below)."""

import html
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
recs = [json.loads(l) for l in open(os.path.join(R, "sweep.jsonl"))]
recs = [r for r in recs if "ms" in r]
PROFILE = json.load(open(os.path.join(R, "profile.json"))) if os.path.exists(os.path.join(R, "profile.json")) else {}


def runner(r):
    fw, mode = r["framework"], r.get("mode", "")
    if fw == "warp":
        return "warp"
    if fw == "jax":
        return "jax"
    if mode.startswith("compile+graph"):
        if "max-autotune" in mode:
            return "torch-ma"
        return "torch-cg-sdpa" if (r.get("attn") == "sdpa" and r.get("model") == "gpt") else "torch-cg"
    return "torch-eager"


def find(**kw):
    out = [r for r in recs if all(r.get(k) == v for k, v in kw.items() if k != "runner") and ("runner" not in kw or runner(r) == kw["runner"])]
    return out[-1] if out else None


def ms(**kw):
    r = find(**kw)
    return r["ms"] if r else None


NAMES = {
    "warp": "Warp",
    "torch-eager": "PyTorch eager",
    "torch-cg": "PyTorch compile + graph",
    "torch-cg-sdpa": "PyTorch compile + graph (SDPA)",
    "jax": "JAX jit",
}
MODEL_NAMES = {"gpt": "Transformer", "mlp": "MLP", "lstm": "LSTM"}
PREC = {"fp32": "FP32 / TF32", "bf16": "BF16 mixed", "fp16": "FP16 mixed"}
COLOR = {"torch-eager": "var(--c-eager)", "jax": "var(--c-jax)", "torch-cg": "var(--c-torch)", "warp": "var(--c-warp)"}


def fmt(v):
    if v is None:
        return "–"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    if v >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def chip(sp):
    cls = "win" if sp >= 1.05 else ("lose" if sp < 0.95 else "par")
    return f"<span class='chip {cls}'>{sp:.2f}×</span>"


# ---------------------------------------------------------------------------------------------------------------------
# speedup chart: rows = configurations, bars = Warp speedup over each other framework (other ms / Warp ms)

OTHERS = ["torch-eager", "jax", "torch-cg"]


def speedup_chart(rows, title, note):
    """rows: list of (label, warp_ms, {runner: ms})."""
    vals = [o / w for _, w, d in rows for o in d.values() if o and w]
    xmax = 4.0  # bars beyond 4x are clipped (marked with an arrow) and keep their value label
    LW, PW, RH, BH, GAP = 178, 470, 0, 9, 2
    nb = len(OTHERS)
    RH = nb * BH + (nb - 1) * GAP + 14
    TOP, BOT = 8, 30
    H = TOP + len(rows) * RH + BOT
    W = LW + PW + 52
    sx = lambda v: LW + v / xmax * PW  # noqa: E731
    parts = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='{html.escape(title)}'>"]
    step = 1
    for t in range(0, int(xmax) + 1, step):
        x = sx(t)
        parts.append(f"<line class='grid' x1='{x:.1f}' x2='{x:.1f}' y1='{TOP - 4}' y2='{H - BOT + 2}'/>")
        parts.append(f"<text class='tick' x='{x:.1f}' y='{H - BOT + 16}' text-anchor='middle'>{t}×</text>")
    x1 = sx(1.0)
    parts.append(f"<line class='parity' x1='{x1:.1f}' x2='{x1:.1f}' y1='{TOP - 6}' y2='{H - BOT + 4}'/>")
    parts.append(f"<text class='tick strong' x='{x1 + 4:.1f}' y='{TOP + 2}' >Warp = 1×</text>" if False else "")
    for i, (label, w, d) in enumerate(rows):
        y0 = TOP + i * RH
        lines = label.split("\n")
        for k, ln in enumerate(lines):
            cls = "rowlabel" if k == 0 else "rowsub"
            parts.append(f"<text class='{cls}' x='{LW - 10}' y='{y0 + 11 + k * 13}' text-anchor='end'>{html.escape(ln)}</text>")
        for j, key in enumerate(OTHERS):
            o = d.get(key)
            yb = y0 + j * (BH + GAP)
            if not o or not w:
                continue
            sp = o / w
            xe = sx(min(sp, xmax))
            tip = f"{label.replace(chr(10), ' · ')} | {NAMES[key]}: {fmt(o)} ms vs Warp {fmt(w)} ms → Warp {sp:.2f}× faster"
            parts.append(
                f"<path class='bar' data-tip='{html.escape(tip)}' style='fill:{COLOR[key]}' "
                f"d='M{LW},{yb} H{xe - 2:.1f} a2,2 0 0 1 2,2 V{yb + BH - 2} a2,2 0 0 1 -2,2 H{LW} Z'/>"
            )
            clip = sp > xmax
            if clip:
                parts.append(f"<path class='clipmark' d='M{xe + 2:.1f},{yb - 1} l5,{BH / 2 + 1:.1f} l-5,{BH / 2 + 1:.1f} Z' style='fill:{COLOR[key]}'/>")
            parts.append(f"<text class='val' x='{xe + (10 if clip else 4):.1f}' y='{yb + BH - 1}'>{sp:.2f}×</text>")
    parts.append(f"<text class='axlabel' x='{LW + PW / 2:.0f}' y='{H - 2}' text-anchor='middle'>{html.escape(note)}</text>")
    parts.append("</svg>")
    legend = "".join(f"<span class='lg'><i style='background:{COLOR[k]}'></i>{NAMES[k]}</span>" for k in OTHERS)
    return f"<figure class='panel'><figcaption>{html.escape(title)}</figcaption><div class='legend'>{legend}</div>{''.join(parts)}</figure>"


def abs_table(rows, cols):
    """rows: (label, {runner: ms}); cols: runner keys."""
    head = "".join(f"<th class='num'>{NAMES[c]}</th>" for c in cols)
    body = []
    for label, d in rows:
        w = d.get("warp")
        others = [d[c] for c in cols if c != "warp" and d.get(c)]
        best = min(others) if others else None
        cells = "".join(f"<td class='num{' strong' if c == 'warp' else ''}'>{fmt(d.get(c))}</td>" for c in cols)
        sp = chip(best / w) if (best and w) else "–"
        body.append(f"<tr><td class='cfg'>{html.escape(label)}</td>{cells}<td class='num'>{sp}</td></tr>")
    return (
        f"<div class='tablewrap'><table><thead><tr><th>Configuration (ms per step)</th>{head}"
        f"<th class='num'>Warp vs fastest other</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def training_section():
    rows, trows = [], []
    for model in ("gpt", "lstm", "mlp"):
        for prec in ("fp32", "bf16"):
            kw = dict(model=model, task="train", precision=prec, batch=512)
            d = {k: ms(runner=k, **kw) for k in ("warp", "torch-eager", "torch-cg", "torch-cg-sdpa", "jax")}
            if not d["warp"]:
                continue
            label = f"{MODEL_NAMES[model]}\n{PREC[prec]}"
            rows.append((label, d["warp"], {k: d[k] for k in OTHERS}))
            trows.append((f"{MODEL_NAMES[model]}, {PREC[prec]}", d))
    cols = ["warp", "torch-eager", "torch-cg", "jax"]
    if any(d.get("torch-cg-sdpa") for _, d in trows):
        cols.insert(3, "torch-cg-sdpa")
    return rows, trows, cols


def infer_section():
    rows, trows = [], []
    for model in ("gpt", "lstm", "mlp"):
        for prec in ("fp32", "bf16"):
            for batch in (512, 4096):
                kw = dict(model=model, task="infer", precision=prec, batch=batch, robot="ant")
                d = {k: ms(runner=k, **kw) for k in ("warp", "torch-eager", "torch-cg", "jax")}
                if not d["warp"]:
                    continue
                label = f"{MODEL_NAMES[model]}, {batch} envs\n{PREC[prec]}"
                rows.append((label, d["warp"], {k: d[k] for k in OTHERS}))
                trows.append((f"{MODEL_NAMES[model]}, {PREC[prec]}, {batch} envs", d))
    return rows, trows, ["warp", "torch-eager", "torch-cg", "jax"]


# ---------------------------------------------------------------------------------------------------------------------
# FlashNeRD: throughput vs batch (log-log), one panel per geometry

BATCHES = [16, 1024, 16384, 131072]
PAPER = {"cartpole": {16: (0.0805, 0.174), 16384: (1.22, 48.1), 512000: (1.22, 67.7)}, "g1": {16: (0.0698, 0.137), 16384: (0.999, 20.9), 512000: (0.976, 24.8)}}


def flash_points(robot):
    series = {}
    for b in BATCHES:
        for key, kw in (
            ("warp-flash", dict(model="flashnerd", runner="warp")),
            ("torch-flash", dict(model="flashnerd", runner="torch-cg")),
            ("warp-nerd", dict(model="gpt", runner="warp")),
            ("torch-nerd", dict(model="gpt", runner="torch-cg")),
        ):
            r = find(robot=robot, batch=b, task="infer", **kw)
            if r and r.get("precision") == "fp16":
                series.setdefault(key, []).append((b, b / r["ms"] / 1e3, r["ms"]))
    return series


SERIES_STYLE = {
    "warp-flash": ("var(--c-warp)", "", "Warp FlashNeRD"),
    "torch-flash": ("var(--c-torch)", "", "PyTorch FlashNeRD"),
    "warp-nerd": ("var(--c-warp)", "5 4", "Warp NeRD"),
    "torch-nerd": ("var(--c-torch)", "5 4", "PyTorch NeRD"),
}


def flash_chart(robot, title):
    s = flash_points(robot)
    if not s:
        return ""
    W, H, L, Rr, T, B = 440, 270, 54, 112, 12, 38
    ys = [v for pts in s.values() for _, v, _ in pts]
    ylo, yhi = 10 ** math.floor(math.log10(min(ys))), 10 ** math.ceil(math.log10(max(ys)))
    xlo, xhi = math.log10(BATCHES[0]), math.log10(BATCHES[-1])
    sx = lambda b: L + (math.log10(b) - xlo) / (xhi - xlo) * (W - L - Rr)  # noqa: E731
    sy = lambda v: T + (1 - (math.log10(v) - math.log10(ylo)) / (math.log10(yhi) - math.log10(ylo))) * (H - T - B)  # noqa: E731
    p = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='{html.escape(title)}'>"]
    e = math.log10(ylo)
    while e <= math.log10(yhi) + 1e-9:
        v = 10**e
        y = sy(v)
        p.append(f"<line class='grid' x1='{L}' x2='{W - Rr}' y1='{y:.1f}' y2='{y:.1f}'/>")
        lab = f"{v:g}" if v >= 0.01 else f"{v:.0e}"
        p.append(f"<text class='tick' x='{L - 6}' y='{y + 3:.1f}' text-anchor='end'>{lab}</text>")
        e += 1
    for b in BATCHES:
        x = sx(b)
        p.append(f"<line class='grid' x1='{x:.1f}' x2='{x:.1f}' y1='{T}' y2='{H - B}'/>")
        lab = f"{b // 1024}k" if b >= 1024 else str(b)
        p.append(f"<text class='tick' x='{x:.1f}' y='{H - B + 15}' text-anchor='middle'>{lab}</text>")
    p.append(f"<text class='axlabel' x='{(L + W - Rr) / 2:.0f}' y='{H - 4}' text-anchor='middle'>environments (batch), log scale</text>")
    p.append(f"<text class='axlabel' x='12' y='{(T + H - B) / 2:.0f}' text-anchor='middle' transform='rotate(-90 12 {(T + H - B) / 2:.0f})'>M transitions / s</text>")
    ends = []
    for key in ("warp-nerd", "torch-nerd", "warp-flash", "torch-flash"):
        pts = s.get(key)
        if not pts:
            continue
        col, dash, name = SERIES_STYLE[key]
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(b):.1f},{sy(v):.1f}" for i, (b, v, _) in enumerate(pts))
        p.append(f"<path class='line' d='{d}' style='stroke:{col}' stroke-dasharray='{dash}'/>")
        for b, v, m in pts:
            tip = f"{name}, {b} envs: {v:.3g} M transitions/s ({fmt(m)} ms per step)"
            p.append(f"<circle class='dot' cx='{sx(b):.1f}' cy='{sy(v):.1f}' r='4' style='fill:{col}' data-tip='{html.escape(tip)}'/>")
        b, v, _ = pts[-1]
        ends.append([sy(v), name])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 13)
    for y, name in ends:
        p.append(f"<text class='endlabel' x='{W - Rr + 8}' y='{y + 4:.1f}'>{html.escape(name)}</text>")
    p.append("</svg>")
    return f"<figure class='panel'><figcaption>{html.escape(title)}</figcaption>{''.join(p)}</figure>"


def flash_table():
    out = []
    for robot, label in (("cartpole", "CartPole geometry (2.7M parameters)"), ("g1", "G1 geometry (10.7M parameters)")):
        s = flash_points(robot)
        get = lambda k, b: next((x for x in s.get(k, []) if x[0] == b), None)  # noqa: E731
        for b in BATCHES:
            wf, tf, wn, tn = (get(k, b) for k in ("warp-flash", "torch-flash", "warp-nerd", "torch-nerd"))
            ma = find(robot=robot, batch=b, model="flashnerd", runner="torch-ma")
            if not wf:
                continue
            cells = [
                fmt(wf[2]),
                fmt(tf[2]) if tf else "–",
                fmt(ma["ms"]) if ma else "–",
                fmt(wn[2]) if wn else "–",
                fmt(tn[2]) if tn else "–",
            ]
            sp = chip(tf[2] / wf[2]) if tf else "–"
            ratio = f"{wn[2] / wf[2]:.1f}×" if wn else "–"
            out.append(
                f"<tr><td class='cfg'>{label if b == BATCHES[0] else ''}</td><td class='num'>{b:,}</td>"
                + "".join(f"<td class='num{' strong' if i == 0 else ''}'>{c}</td>" for i, c in enumerate(cells))
                + f"<td class='num'>{sp}</td><td class='num'>{ratio}</td></tr>"
            )
    return (
        "<div class='tablewrap'><table><thead><tr><th>Geometry</th><th class='num'>Envs</th>"
        "<th class='num'>Warp FlashNeRD</th><th class='num'>PyTorch FlashNeRD</th><th class='num'>PyTorch, max-autotune</th>"
        "<th class='num'>Warp NeRD</th><th class='num'>PyTorch NeRD</th><th class='num'>Warp vs PyTorch (FlashNeRD)</th>"
        f"<th class='num'>FlashNeRD vs NeRD (Warp)</th></tr></thead><tbody>{''.join(out)}</tbody></table></div>"
    )


# ---------------------------------------------------------------------------------------------------------------------
# where the time goes (Warp transformer training step, nsys kernel sums)

CAT_COLORS = {
    "GEMMs (cuBLASLt)": "var(--k1)",
    "Attention": "var(--k2)",
    "LayerNorm + residual": "var(--k3)",
    "GELU": "var(--k4)",
    "Adam + clipping": "var(--k5)",
    "Other": "var(--k6)",
}


def breakdown_chart():
    if not PROFILE.get("breakdown"):
        return ""
    rows = PROFILE["breakdown"]  # {label: {cat: us}}
    W, L, PW, RH = 720, 190, 480, 34
    H = 10 + len(rows) * RH + 6
    tmax = max(sum(v.values()) for v in rows.values())
    sx = lambda us: us / tmax * PW  # noqa: E731
    p = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Kernel time breakdown'>"]
    for i, (label, cats) in enumerate(rows.items()):
        y = 10 + i * RH
        p.append(f"<text class='rowlabel' x='{L - 10}' y='{y + 15}' text-anchor='end'>{html.escape(label)}</text>")
        x = L
        for cat, col in CAT_COLORS.items():
            us = cats.get(cat, 0.0)
            if us <= 0:
                continue
            w = sx(us)
            tip = f"{label} · {cat}: {us / 1000:.2f} ms"
            p.append(f"<rect class='seg' x='{x:.1f}' y='{y}' width='{max(w - 2, 0.5):.1f}' height='20' rx='2' style='fill:{col}' data-tip='{html.escape(tip)}'/>")
            x += w
        p.append(f"<text class='val' x='{x + 4:.1f}' y='{y + 15}'>{sum(cats.values()) / 1000:.1f} ms</text>")
    p.append("</svg>")
    legend = "".join(f"<span class='lg'><i style='background:{c}'></i>{k}</span>" for k, c in CAT_COLORS.items())
    head = "".join(f"<th class='num'>{html.escape(k)}</th>" for k in CAT_COLORS)
    body = "".join(
        f"<tr><td class='cfg'>{html.escape(label)}</td>"
        + "".join(f"<td class='num'>{cats.get(k, 0.0) / 1000:.2f}</td>" for k in CAT_COLORS)
        + f"<td class='num strong'>{sum(cats.values()) / 1000:.2f}</td></tr>"
        for label, cats in rows.items()
    )
    table = (
        f"<div class='tablewrap'><table><thead><tr><th>Kernel time (ms)</th>{head}<th class='num'>Total</th></tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )
    return (
        "<figure class='panel'><figcaption>Warp transformer training step, kernel time by category (nsys, NeRD-Ant, "
        f"batch 512 × 10)</figcaption><div class='legend'>{legend}</div>{''.join(p)}</figure>{table}"
    )


# ---------------------------------------------------------------------------------------------------------------------


def stat_tiles():
    tiles = []

    def best_other(d, keys):
        v = [d[k] for k in keys if d.get(k)]
        return min(v) if v else None

    g = {k: ms(model="gpt", task="train", precision="bf16", batch=512, runner=k) for k in ("warp", "torch-cg", "torch-eager", "jax")}
    if g["warp"]:
        b = best_other(g, ("torch-cg", "torch-eager", "jax"))
        tiles.append((f"{b / g['warp']:.2f}×", "Transformer training, BF16", f"Warp {fmt(g['warp'])} ms vs best other {fmt(b)} ms per step (NeRD-Ant, 512 windows × 10)"))
    l = {k: ms(model="lstm", task="train", precision="bf16", batch=512, runner=k) for k in ("warp", "torch-cg", "torch-eager", "jax")}
    if l["warp"]:
        b = best_other(l, ("torch-cg", "torch-eager", "jax"))
        tiles.append((f"{b / l['warp']:.2f}×", "LSTM training, BF16", f"Warp {fmt(l['warp'])} ms vs best other {fmt(b)} ms (cuDNN LSTM is the PyTorch eager path)"))
    wg = find(robot="g1", batch=16384, model="flashnerd", runner="warp")
    tg = find(robot="g1", batch=16384, model="flashnerd", runner="torch-cg")
    wf = find(robot="cartpole", batch=16384, model="flashnerd", runner="warp")
    tf = find(robot="cartpole", batch=16384, model="flashnerd", runner="torch-cg")
    if wg and tg and wf and tf:
        tiles.append((f"{tg['ms'] / wg['ms']:.2f}×", "FlashNeRD streaming vs PyTorch", f"G1 geometry, 16,384 envs: Warp {fmt(wg['ms'])} ms vs torch.compile + CUDA graph {fmt(tg['ms'])} ms (CartPole: {tf['ms'] / wf['ms']:.2f}×)"))
    wn = find(robot="cartpole", batch=16384, model="gpt", runner="warp")
    if wf and wn:
        tiles.append((f"{wn['ms'] / wf['ms']:.0f}×", "FlashNeRD vs NeRD rollout", f"Warp, 16,384 envs: {wf['ms']:.1f} ms vs {wn['ms']:.1f} ms per step at matched size (2.7M parameters)"))
    return "".join(f"<div class='stat'><div class='big'>{a}</div><div class='lbl'>{html.escape(b)}</div><div class='sub'>{html.escape(c)}</div></div>" for a, b, c in tiles)


def main(out):
    tr_rows, tr_table, tr_cols = training_section()
    in_rows, in_table, in_cols = infer_section()
    tpl = open(os.path.join(ROOT, "bench", "report_template.html")).read()
    subs = {
        "STATS": stat_tiles(),
        "TRAIN_CHART": speedup_chart(tr_rows, "Training step: Warp speedup over each framework", "Warp speedup (other time ÷ Warp time); right of the 1× line means Warp is faster") if tr_rows else "",
        "TRAIN_TABLE": abs_table(tr_table, tr_cols) if tr_table else "",
        "INFER_CHART": speedup_chart(in_rows, "Rollout step: Warp speedup over each framework", "Warp speedup (other time ÷ Warp time)") if in_rows else "",
        "INFER_TABLE": abs_table(in_table, in_cols) if in_table else "",
        "FLASH_CHARTS": flash_chart("cartpole", "CartPole geometry · 2.7M parameters · FP16") + flash_chart("g1", "G1 geometry · 10.7M parameters · FP16"),
        "FLASH_TABLE": flash_table(),
        "BREAKDOWN": breakdown_chart(),
        "PROFILE_NOTE": html.escape(PROFILE.get("note", "")),
    }
    for k, v in subs.items():
        tpl = tpl.replace("{{" + k + "}}", v)
    open(out, "w").write(tpl)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "report.html"))
