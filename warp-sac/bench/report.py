"""Generate the results page (results/report.html) from the benchmark JSON files."""
import html, json, math

R = "results"
tf = json.load(open(f"{R}/compare_tf32.json"))
bf = json.load(open(f"{R}/compare_bf16.json"))
curves = {(fw, p): json.load(open(f"{R}/curve_{fw}_{p}.json"))["log"] for fw in ("warp", "torch", "jax") for p in ("tf32", "bf16")}
COLD = {"tf32": (5.6, 0.7), "bf16": (9.4, 0.7)}  # bench/cold_start.py: empty / warm kernel cache (s)
RUNNERS = [("warp", "Warp"), ("torch eager", "PyTorch eager"), ("torch compile+graph", "PyTorch compile + graph"), ("jax", "JAX (jit)")]


LABELS = {
    "pendulum (1024 envs, batch 8192)": "1 pendulum per env · 1024 envs · batch 8192",
    "12-pendulum (4096 envs, batch 8192)": "12 pendulums per env · 4096 envs · batch 8192",
    "pendulum (1024 envs, batch 1024)": "1 pendulum per env · 1024 envs · batch 1024",
}


def fmt(v):
    return "–" if v is None else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")


def timing_table(data):
    rows = []
    for cname, res in data.items():
        cells = []
        warp = res["warp"]["ms_per_iter"]
        others = [res[k]["ms_per_iter"] for k, _ in RUNNERS[1:] if res.get(k, {}).get("ms_per_iter")]
        best_other = min(others)
        for key, _ in RUNNERS:
            v = res.get(key, {}).get("ms_per_iter")
            cls = " strong" if key == "warp" else ""
            cells.append(f"<td class='num{cls}'>{fmt(v)}</td>")
        sp = best_other / warp
        chip = "win" if sp >= 1.05 else ("lose" if sp < 0.95 else "par")
        rows.append(f"<tr><td class='cfg'>{html.escape(LABELS.get(cname, cname))}</td>{''.join(cells)}<td><span class='chip {chip}'>{sp:.2f}×</span></td></tr>")
    head = "".join(f"<th class='num'>{h}</th>" for _, h in RUNNERS)
    return f"<div class='tablewrap'><table><thead><tr><th>Configuration</th>{head}<th>Warp vs fastest other</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


def setup_table():
    rows = []
    for prec, data in (("TF32", tf), ("bf16", bf)):
        cfg = data["pendulum (1024 envs, batch 8192)"]
        cold, warm = COLD[prec.lower()]
        t = cfg["torch compile+graph"]["setup_s"]
        j = cfg["jax"]["setup_s"]
        rows.append(
            f"<tr><td class='cfg'>{prec}</td><td class='num strong'>{cold:.1f} / {warm:.1f}</td><td class='num'>{t:.1f}</td>"
            f"<td class='num'>{j:.0f} + about 75</td></tr>"
        )
    return (
        "<div class='tablewrap'><table><thead><tr><th>Precision</th><th class='num'>Warp: empty / warm kernel cache</th>"
        "<th class='num'>PyTorch compile + capture</th><th class='num'>JAX: XLA compile + slow start</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


# ---- learning-curve chart (static SVG, two panels sharing the y scale)
W, H, PADL, PADR, PADT, PADB = 330, 230, 52, 64, 14, 34
YMIN, YMAX = -1100.0, -100.0
XS = [200, 400, 600, 800, 1000, 1200]
SERIES = [("warp", "Warp", "s1", "circle"), ("torch", "PyTorch", "s2", "square"), ("jax", "JAX", "s3", "triangle")]


def sx(x):
    return PADL + (x - 200) / 1000 * (W - PADL - PADR)


def sy(y):
    return PADT + (YMAX - y) / (YMAX - YMIN) * (H - PADT - PADB)


def marker(shape, x, y, cls):
    if shape == "circle":
        return f"<circle class='mk {cls}' cx='{x:.1f}' cy='{y:.1f}' r='4'/>"
    if shape == "square":
        return f"<rect class='mk {cls}' x='{x - 3.6:.1f}' y='{y - 3.6:.1f}' width='7.2' height='7.2' rx='1'/>"
    return f"<path class='mk {cls}' d='M{x:.1f},{y - 4.6:.1f} L{x + 4.4:.1f},{y + 3.2:.1f} L{x - 4.4:.1f},{y + 3.2:.1f} Z'/>"


def panel(prec, title):
    parts = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Episode return per iteration, {title}' data-prec='{prec}'>"]
    for yt in (-1000, -800, -600, -400, -200):
        y = sy(yt)
        parts.append(f"<line class='grid' x1='{PADL}' x2='{W - PADR}' y1='{y:.1f}' y2='{y:.1f}'/>")
        parts.append(f"<text class='tick' x='{PADL - 6}' y='{y + 4:.1f}' text-anchor='end'>{yt}</text>")
    for xt in XS:
        parts.append(f"<text class='tick' x='{sx(xt):.1f}' y='{H - PADB + 16}' text-anchor='middle'>{xt}</text>")
    parts.append(f"<line class='axis' x1='{PADL}' x2='{W - PADR}' y1='{H - PADB}' y2='{H - PADB}'/>")
    ends = []
    for key, name, cls, shape in SERIES:
        pts = [(r["iteration"], r["return"]) for r in curves[(key, prec)] if r["return"] == r["return"]]
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        parts.append(f"<path class='line {cls}' d='{d}'/>")
        for x, y in pts:
            parts.append(marker(shape, sx(x), sy(y), cls))
        ends.append((sy(pts[-1][1]), name, cls))
    # direct labels at the right end, de-overlapped vertically
    ends.sort()
    placed = []
    for y, name, cls in ends:
        if placed and y - placed[-1] < 12:
            y = placed[-1] + 12
        placed.append(y)
        parts.append(f"<text class='endlabel' x='{W - PADR + 8}' y='{y + 4:.1f}'>{name}</text>")
    parts.append(f"<line class='crosshair' x1='0' x2='0' y1='{PADT}' y2='{H - PADB}' visibility='hidden'/>")
    parts.append(f"<rect class='hit' x='{PADL}' y='{PADT}' width='{W - PADL - PADR}' height='{H - PADT - PADB}'/>")
    parts.append("</svg>")
    return f"<figure class='panel'><figcaption>{title}</figcaption>{''.join(parts)}<div class='readout' aria-live='polite'></div></figure>"


def curve_table():
    rows = []
    for prec, label in (("tf32", "TF32"), ("bf16", "bf16")):
        for key, name, _, _ in SERIES:
            vals = {r["iteration"]: r["return"] for r in curves[(key, prec)]}
            cells = "".join(f"<td class='num'>{vals.get(x, float('nan')):.0f}</td>" for x in XS)
            rows.append(f"<tr><td class='cfg'>{label}</td><td>{name}</td>{cells}</tr>")
    head = "".join(f"<th class='num'>{x}</th>" for x in XS)
    return f"<div class='tablewrap'><table><thead><tr><th>Precision</th><th>Framework</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


cfg = bf["pendulum (1024 envs, batch 8192)"]
w, t, j = cfg["warp"]["ms_per_iter"], cfg["torch compile+graph"]["ms_per_iter"], cfg["jax"]["ms_per_iter"]
stats = (
    f"<div class='stat'><div class='big'>{w:.1f} ms</div><div class='sub'>per Warp training iteration</div></div>"
    f"<div class='stat'><div class='big'>{t / w:.2f}×</div><div class='sub'>faster than PyTorch compile + CUDA graph ({t:.1f} ms)</div></div>"
    f"<div class='stat'><div class='big'>{j / w:.2f}×</div><div class='sub'>faster than JAX jit ({j:.1f} ms)</div></div>"
)
data_js = json.dumps({p: {k: [[r["iteration"], r["return"]] for r in curves[(k, p)]] for k, _, _, _ in SERIES} for p in ("tf32", "bf16")})
tpl = open("bench/report_template.html").read()
page = (tpl.replace("{{STATS}}", stats).replace("{{TF32}}", timing_table(tf)).replace("{{BF16}}", timing_table(bf)).replace("{{SETUP}}", setup_table())
        .replace("{{CHART}}", panel("tf32", "TF32") + panel("bf16", "bf16 mixed precision"))
        .replace("{{CURVE_TABLE}}", curve_table()).replace("{{DATA}}", data_js))
open(f"{R}/report.html", "w").write(page)
print("written results/report.html")
