"""Generate the public report page (index.html) from the measured results. Not published itself."""

import html
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

OUT = sys.argv[1]
REPO = os.path.dirname(os.path.dirname(HERE))
SCRATCH = os.path.join(HERE, "data_root")
SAC = os.path.join(REPO, "warp-sac/results")
PPO = os.path.join(REPO, "warp-playground/results")

esc = html.escape

# ---------------------------------------------------------------------------------------------------------------------
# data

sac_tf = json.load(open(f"{SAC}/compare_tf32.json"))
sac_bf = json.load(open(f"{SAC}/compare_bf16.json"))
sac_curves = {(fw, p): json.load(open(f"{SAC}/curve_{fw}_{p}.json"))["log"] for fw in ("warp", "torch", "jax") for p in ("tf32", "bf16")}
sac_breakdown = json.load(open(f"{HERE}/data/sac_breakdown.json"))
SAC_CFG = [
    ("pendulum (1024 envs, batch 8192)", "1 pendulum per env, 1,024 envs, batch 8,192"),
    ("12-pendulum (4096 envs, batch 8192)", "12 pendulums per env, 4,096 envs, batch 8,192"),
    ("pendulum (1024 envs, batch 1024)", "1 pendulum per env, 1,024 envs, batch 1,024"),
]


def g1(n, mode):
    return json.load(open(f"{HERE}/data/g1/warp_g1_n{n}_{mode}.json"))["summary"]["iteration_ms"]


def torch_g1(n):
    d = json.load(open(f"{PPO}/torch_g1_n{n}.json"))
    its = sorted(r["iteration_s"] * 1000 for r in d[4:])
    return its[len(its) // 2]


ppo_curves = {
    "Cartpole balance": (json.load(open(f"{PPO}/torch_cartpole_200.json")), json.load(open(f"{PPO}/warp_cartpole_200_parity.json"))["log"]),
    "SO101 pick cube": (json.load(open(f"{PPO}/torch_pick_300.json")), json.load(open(f"{PPO}/warp_pick_300_parity_pdl.json"))["log"]),
    "G1 whole-body tracking": (json.load(open(f"{PPO}/torch_g1_300.json")), json.load(open(f"{PPO}/warp_g1_300_parity_pdl.json"))["log"]),
}
g1_split = json.load(open(f"{HERE}/data/g1/warp_g1_n4096_full_split.json"))["log"][-1]
torch_g1_300 = json.load(open(f"{PPO}/torch_g1_300.json"))


def med(vals):
    vals = sorted(vals)
    return vals[len(vals) // 2]


tg1_coll = med([r["collection_s"] * 1000 for r in torch_g1_300[10:]])
tg1_learn = med([r["learning_s"] * 1000 for r in torch_g1_300[10:]])

# ---------------------------------------------------------------------------------------------------------------------
# chart helpers (HTML/CSS bars stay readable at phone width; line charts are SVG)


def fmt_ms(v, unit="ms"):
    if v >= 100:
        return f"{v:,.0f} {unit}"
    if v >= 10:
        return f"{v:.1f} {unit}"
    return f"{v:.2f} {unit}"


def bars(groups, unit="ms", caption=""):
    """groups: [(group label, [(series label, value, css class, chip text or None)])]; each group scaled to its max."""
    out = [f"<div class='bars' role='figure' aria-label='{esc(caption)}'>"]
    for glabel, items in groups:
        vmax = max(v for _, v, _, _ in items)
        out.append(f"<div class='bgroup'><div class='bglabel'>{esc(glabel)}</div>")
        for slabel, v, cls, chip in items:
            w = 100.0 * v / vmax
            tip = f"{slabel}: {fmt_ms(v, unit)}" + (f" ({chip})" if chip else "")
            chip_html = f"<span class='chip'>{esc(chip)}</span>" if chip else ""
            out.append(
                f"<div class='brow' data-tip='{esc(tip)}'><div class='blabel'>{esc(slabel)}</div>"
                f"<div class='btrack'><div class='bfill {cls}' style='width:{w:.2f}%'></div></div>"
                f"<div class='bval'>{esc(fmt_ms(v, unit))}{chip_html}</div></div>"
            )
        out.append("</div>")
    out.append("</div>")
    return "".join(out)


def stacked(rows, segments, unit="ms", caption=""):
    """rows: [(label, {segment: value})]; widths share one scale (the largest row total)."""
    tmax = max(sum(v.values()) for _, v in rows)
    out = [f"<div class='stack' role='figure' aria-label='{esc(caption)}'><div class='legend'>"]
    for name, cls in segments:
        out.append(f"<span><i class='sw {cls}'></i>{esc(name)}</span>")
    out.append("</div>")
    for label, vals in rows:
        total = sum(vals.values())
        out.append(f"<div class='srow'><div class='slabel'>{esc(label)}</div><div class='strack' style='width:{100 * total / tmax:.2f}%'>")
        for name, cls in segments:
            v = vals.get(name, 0.0)
            if v <= 0:
                continue
            tip = f"{label} · {name}: {fmt_ms(v, unit)} ({100 * v / total:.0f}%)"
            out.append(f"<div class='sseg {cls}' style='flex:{v:.4f}' data-tip='{esc(tip)}'></div>")
        out.append(f"</div><div class='sval'>{esc(fmt_ms(total, unit))}</div></div>")
    out.append("</div>")
    return "".join(out)


def line_panel(title, series, xlabel, ylabel, ymin, ymax, yticks, xmin, xmax, xticks, note=""):
    """series: [(name, css class, marker, [(x, y)])]. Static SVG plus data for the crosshair readout."""
    W, H, L, R, T, B = 480, 300, 58, 74, 16, 44

    def sx(x):
        return L + (x - xmin) / (xmax - xmin) * (W - L - R)

    def sy(y):
        return T + (ymax - y) / (ymax - ymin) * (H - T - B)

    p = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='{esc(title)}'>"]
    for yt in yticks:
        p.append(f"<line class='grid' x1='{L}' x2='{W - R}' y1='{sy(yt):.1f}' y2='{sy(yt):.1f}'/>")
        p.append(f"<text class='tick' x='{L - 7}' y='{sy(yt) + 4:.1f}' text-anchor='end'>{yt:g}</text>")
    for xt in xticks:
        p.append(f"<text class='tick' x='{sx(xt):.1f}' y='{H - B + 18}' text-anchor='middle'>{xt:g}</text>")
    p.append(f"<line class='axis' x1='{L}' x2='{W - R}' y1='{H - B}' y2='{H - B}'/>")
    p.append(f"<text class='atitle' x='{(L + W - R) / 2:.0f}' y='{H - 6}' text-anchor='middle'>{esc(xlabel)}</text>")
    p.append(f"<text class='atitle' x='14' y='{(T + H - B) / 2:.0f}' text-anchor='middle' transform='rotate(-90 14 {(T + H - B) / 2:.0f})'>{esc(ylabel)}</text>")
    ends = []
    data = {}
    for name, cls, marker, pts in series:
        pts = [(x, y) for x, y in pts if y == y]
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        p.append(f"<path class='ln {cls}' d='{d}'/>")
        if marker:
            for x, y in pts:
                if marker == "circle":
                    p.append(f"<circle class='mk {cls}' cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='4'/>")
                elif marker == "square":
                    p.append(f"<rect class='mk {cls}' x='{sx(x) - 3.6:.1f}' y='{sy(y) - 3.6:.1f}' width='7.2' height='7.2' rx='1'/>")
                else:
                    p.append(f"<path class='mk {cls}' d='M{sx(x):.1f},{sy(y) - 4.8:.1f} L{sx(x) + 4.6:.1f},{sy(y) + 3.3:.1f} L{sx(x) - 4.6:.1f},{sy(y) + 3.3:.1f} Z'/>")
        ends.append([sy(pts[-1][1]), name])
        data[name] = pts
    ends.sort()
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < 14:
            ends[i][0] = ends[i - 1][0] + 14
    for y, name in ends:
        p.append(f"<text class='endlabel' x='{W - R + 8}' y='{y + 4:.1f}'>{esc(name)}</text>")
    p.append(f"<line class='cross' x1='0' x2='0' y1='{T}' y2='{H - B}' visibility='hidden'/>")
    p.append(f"<rect class='hit' x='{L}' y='{T}' width='{W - L - R}' height='{H - T - B}'/>")
    p.append("</svg>")
    geom = {"W": W, "L": L, "R": R, "xmin": xmin, "xmax": xmax}
    payload = esc(json.dumps({"geom": geom, "series": data}))
    note_html = f"<p class='fignote'>{note}</p>" if note else ""
    return (
        f"<figure class='lpanel' data-chart='{payload}'><figcaption>{esc(title)}</figcaption>{''.join(p)}"
        f"<div class='readout' aria-live='polite'>Hover the chart for values.</div>{note_html}</figure>"
    )


def legend(items):
    return "<div class='legend'>" + "".join(f"<span><i class='sw {c}'></i>{esc(n)}</span>" for n, c in items) + "</div>"


def table(head, rows, num_cols=()):
    h = "".join(f"<th class='{'num' if i in num_cols else ''}'>{esc(c)}</th>" for i, c in enumerate(head))
    body = "".join(
        "<tr>" + "".join(f"<td class='{'num' if i in num_cols else ''}'>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows
    )
    return f"<div class='tablewrap'><table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>"


def sp(a, b):
    return f"{a / b:.2f}×"


# ---------------------------------------------------------------------------------------------------------------------
# sections

# --- tensor micro-benchmarks (µs), PyTorch eager + graph / torch.compile + graph / Warp
TENSOR = [
    ("GEMM 4096³, FP32", 7276, 7222, 7268, "wp.gemm"),
    ("GEMM 4096³, TF32", 2850, 2852, 2861, "wp.gemm"),
    ("Element-wise chain, 64M elements", 9423, 3572, 3575, "wp.map"),
    ("LayerNorm + softmax, 16k × 1k", 733, 366, 366, "row kernel"),
    ("Large MLP training step, 8192 × 1024³", 10468, 9667, 9520, "wp.gemm"),
    ("RL policy training step, 4096 × [64, 512, 256, 128, 24]", 590.5, 526.9, 462.9, "wp.gemm"),
    ("RL policy forward, 4096 × [64, 512, 256, 128, 24]", 175.9, 149.5, 157.0, "wp.gemm"),
    ("Small policy forward, 1024 × [48, 128, 128, 12]", 24.6, 20.5, 19.3, "wp.gemm"),
    ("Actuator network forward, 49152 × [6, 32, 32, 1]", 125.0, 55.6, 36.9, "fused tile kernel"),
]
tensor_groups = []
for name, eager, comp, warp, impl in TENSOR:
    tensor_groups.append(
        (name, [
            ("PyTorch eager + graph", eager, "eager", None),
            ("torch.compile + graph", comp, "torch", None),
            (f"Warp ({impl})", warp, "warp", f"{comp / warp:.2f}× vs compile"),
        ])
    )
TENSOR_CHART = bars(tensor_groups, unit="µs", caption="Tensor workload times")

# --- PPO
ppo_groups = [
    ("Cartpole balance, 4,096 envs (first 30 iterations)", [("PyTorch (RSL-RL)", 117, "torch", None), ("Warp, parity", 59.3, "warp", sp(117, 59.3)), ("Warp, lean", 51.4, "warplean", sp(117, 51.4))]),
    ("SO101 pick cube, 8,192 envs, early training", [("PyTorch (RSL-RL)", 822, "torch", None), ("Warp, parity", 593, "warp", sp(822, 593)), ("Warp, lean", 531, "warplean", sp(822, 531))]),
    ("SO101 pick cube, iteration 300 (grasping)", [("PyTorch (RSL-RL)", 1730, "torch", None), ("Warp, parity", 1567, "warp", sp(1730, 1567))]),
]
for n in (1024, 2048, 4096):
    t = torch_g1(n)
    ppo_groups.append(
        (f"G1 whole-body tracking, {n:,} envs", [("PyTorch (RSL-RL)", t, "torch", None), ("Warp, parity", g1(n, "full"), "warp", sp(t, g1(n, "full"))), ("Warp, lean", g1(n, "kinematics"), "warplean", sp(t, g1(n, "kinematics")))])
    )
PPO_CHART = bars(ppo_groups, caption="PPO iteration times")
G1_SPEEDUPS = {n: (torch_g1(n) / g1(n, "full"), torch_g1(n) / g1(n, "kinematics")) for n in (1024, 2048, 4096)}

PPO_SEG = [("Rollout (simulation, observations, rewards, resets)", "seg1"), ("Update (GAE, minibatch epochs)", "seg2")]
PPO_STACK = stacked(
    [
        ("Cartpole · PyTorch", {PPO_SEG[0][0]: 58, PPO_SEG[1][0]: 57}),
        ("Cartpole · Warp", {PPO_SEG[0][0]: 30, PPO_SEG[1][0]: 25}),
        ("Pick cube early · PyTorch", {PPO_SEG[0][0]: 421, PPO_SEG[1][0]: 402}),
        ("Pick cube early · Warp", {PPO_SEG[0][0]: 217, PPO_SEG[1][0]: 331}),
        ("G1, 4,096 envs · PyTorch", {PPO_SEG[0][0]: tg1_coll, PPO_SEG[1][0]: tg1_learn}),
        ("G1, 4,096 envs · Warp", {PPO_SEG[0][0]: g1_split["rollout_ms"], PPO_SEG[1][0]: g1_split["update_ms"]}),
    ],
    PPO_SEG,
    caption="PPO time per iteration by phase",
)


def ppo_panel(title, ymin, ymax, yticks, xmax, xticks):
    t, w = ppo_curves[title]
    tp = [(r["it"], r["mean_reward"]) for r in t]
    wp_ = [(r["it"], r["mean_episode_return"]) for r in w]
    return line_panel(
        title,
        [("PyTorch", "torch", None, tp), ("Warp", "warp", None, wp_)],
        "PPO iteration",
        "mean episode return",
        ymin, ymax, yticks, 0, xmax, xticks,
    )


PPO_CURVES = (
    ppo_panel("Cartpole balance", 0, 1000, [0, 250, 500, 750, 1000], 200, [0, 50, 100, 150, 200])
    + ppo_panel("SO101 pick cube", -10, 200, [0, 50, 100, 150, 200], 300, [0, 100, 200, 300])
    + ppo_panel("G1 whole-body tracking", -1.6, 1.6, [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], 300, [0, 100, 200, 300])
)

# --- SAC
RUNNERS = [("warp", "Warp", "warp"), ("torch compile+graph", "torch.compile + graph", "torch"), ("jax", "JAX (jit)", "jax"), ("torch eager", "PyTorch eager", "eager")]


def sac_groups(data):
    groups = []
    for key, label in SAC_CFG:
        res = data[key]
        w = res["warp"]["ms_per_iter"]
        items = []
        for rk, rl, cls in RUNNERS:
            v = res[rk]["ms_per_iter"]
            items.append((rl, v, cls, None if rk == "warp" else f"Warp {v / w:.2f}× faster"))
        groups.append((label, items))
    return groups


SAC_TF_CHART = bars(sac_groups(sac_tf), caption="SAC iteration times, TF32")
SAC_BF_CHART = bars(sac_groups(sac_bf), caption="SAC iteration times, bf16")
SEGS = [
    ("GEMM (cuBLASLt)", "seg1"),
    ("LayerNorm + SiLU forward", "seg2"),
    ("LayerNorm + SiLU backward", "seg3"),
    ("Optimizer and target update", "seg4"),
    ("Losses, sampling, environment, other", "seg5"),
]
SAC_STACK = stacked(
    [(f"Warp, {p.upper() if p == 'tf32' else 'bf16'}", {k: v / 1000.0 for k, v in sac_breakdown[p]["categories"].items()}) for p in ("tf32", "bf16")],
    SEGS,
    caption="Warp SAC iteration by kernel family",
)


def sac_panel(prec, title):
    series = []
    for key, name, cls, marker in (("warp", "Warp", "warp", "circle"), ("torch", "PyTorch", "torch", "square"), ("jax", "JAX", "jax", "triangle")):
        series.append((name, cls, marker, [(r["iteration"], r["return"]) for r in sac_curves[(key, prec)]]))
    return line_panel(title, series, "training iteration", "mean episode return", -1100, -100, [-1000, -800, -600, -400, -200], 200, 1200, [200, 400, 600, 800, 1000, 1200])


SAC_CURVES = sac_panel("tf32", "TF32") + sac_panel("bf16", "bf16 mixed precision")
d8 = sac_bf["pendulum (1024 envs, batch 8192)"]
SAC_W, SAC_T, SAC_J = d8["warp"]["ms_per_iter"], d8["torch compile+graph"]["ms_per_iter"], d8["jax"]["ms_per_iter"]
dt8 = sac_tf["pendulum (1024 envs, batch 8192)"]

SETUP_ROWS = []
for prec, cold, warm in (("TF32", 5.6, 0.7), ("bf16", 9.4, 0.7)):
    data = sac_tf if prec == "TF32" else sac_bf
    t_setups = [data[k]["torch compile+graph"]["setup_s"] for k, _ in SAC_CFG]
    j_setups = [data[k]["jax"]["setup_s"] for k, _ in SAC_CFG]
    SETUP_ROWS.append([prec, f"{cold:.1f} s / {warm:.1f} s", f"{min(t_setups):.1f}–{max(t_setups):.1f} s", f"{min(j_setups):.0f}–{max(j_setups):.0f} s, then about 75 s slow"])
SETUP_TABLE = table(["Precision", "Warp (empty / warm kernel cache)", "torch.compile + capture", "JAX compile"], SETUP_ROWS, num_cols=(1, 2, 3))

# --- install footprint (MB)
FOOT = bars(
    [
        ("Warp binaries (this branch vs upstream)", [("warp.so (upstream main)", 205.417, "eager", None), ("warp.so (this branch)", 205.429, "warp", "+12 KB"), ("warp-clang.so (unchanged)", 69.088, "eager", None)]),
        ("cuBLASLt, loaded at runtime only by wp.gemm", [("nvidia-cublas (CUDA 13) wheel, download", 423, "seg1", None), ("libcublasLt.so.13, installed", 542, "seg1", None), ("nvidia-cublas-cu12 wheel, download", 581, "seg1", None), ("libcublasLt.so.12 (CUDA 12.9 toolkit)", 749, "seg1", None)]),
    ],
    unit="MB",
    caption="Install footprint",
)

SAC_STACK_TABLE = table(
    ["Kernel family", "TF32", "bf16"],
    [[esc(name), f"{sac_breakdown['tf32']['categories'].get(name, 0) / 1000:.2f} ms", f"{sac_breakdown['bf16']['categories'].get(name, 0) / 1000:.2f} ms"] for name, _ in SEGS],
    num_cols=(1, 2),
)
FIRSTUSE_TABLE = table(
    ["One-time cost per process", "Measured"],
    [
        ["Load cuBLASLt (dlopen and handle)", "28 ms"],
        ["First GEMM, including cuBLASLt's lazy kernel loading", "about 45 ms"],
        ["Each new shape or layout: plan creation and autotuning over 8 candidates (outside graph capture)", "4–5 ms"],
        ["Host memory once cuBLASLt is loaded and used", "+280 MB"],
        ["GPU memory (workspace and loaded kernels)", "about 34 MiB"],
    ],
    num_cols=(1,),
)
LEGENDS = {
    "TENSOR_LEGEND": legend([("PyTorch eager + graph", "eager"), ("torch.compile + graph", "torch"), ("Warp", "warp")]),
    "PPO_LEGEND": legend([("PyTorch (RSL-RL)", "torch"), ("Warp, parity", "warp"), ("Warp, lean", "warplean")]),
    "SAC_LEGEND": legend([("Warp", "warp"), ("torch.compile + graph", "torch"), ("JAX (jit)", "jax"), ("PyTorch eager", "eager")]),
    "FOOT_LEGEND": legend([("Warp, this branch", "warp"), ("Upstream or unchanged", "eager"), ("cuBLASLt (optional)", "seg1")]),
    "NERD_LEGEND": legend([("Warp", "warp"), ("torch.compile + graph", "torch"), ("JAX (jit)", "jax"), ("PyTorch eager", "eager")]),
    "FLASH_LEGEND": "<div class='legend'><span><i class='sw warp'></i>Warp</span><span><i class='sw torch'></i>torch.compile + graph</span><span>solid: FlashNeRD, one new frame per step</span><span>dashed: NeRD, full 10-frame window per step</span></div>",
}

# --- NeRD / FlashNeRD (sweep of the warp-nerd project)
NERD = os.path.join(REPO, "warp-nerd/results")
nerd_recs = [json.loads(l) for l in open(f"{NERD}/sweep.jsonl")]
nerd_recs = [r for r in nerd_recs if "ms" in r]
nerd_prof = json.load(open(f"{NERD}/profile.json"))["breakdown"]


def nerd_runner(r):
    if r["framework"] in ("warp", "jax"):
        return r["framework"]
    mode = r.get("mode", "")
    if mode.startswith("compile+graph"):
        if "max-autotune" in mode:
            return "torch-ma"
        return "torch-cg-sdpa" if (r.get("attn") == "sdpa" and r.get("model") == "gpt") else "torch-cg"
    return "torch-eager"


def nerd_find(runner, **kw):
    out = [r for r in nerd_recs if nerd_runner(r) == runner and all(r.get(k) == v for k, v in kw.items())]
    return out[-1]["ms"] if out else None


NMODEL = {"gpt": "Transformer", "lstm": "LSTM", "mlp": "MLP"}
NPREC = {"fp32": "FP32 / TF32", "bf16": "BF16 mixed"}
NRUN = [("warp", "Warp", "warp"), ("torch-cg", "torch.compile + graph", "torch"), ("jax", "JAX (jit)", "jax"), ("torch-eager", "PyTorch eager", "eager")]


def nchip(v, w):
    return f"Warp {v / w:.2f}× faster" if v >= w else f"{w / v:.2f}× faster than Warp"


def nerd_groups(task, models, batches):
    groups = []
    for model in models:
        for prec in ("fp32", "bf16"):
            for b in batches:
                kw = dict(model=model, task=task, precision=prec, batch=b)
                w = nerd_find("warp", **kw)
                items = []
                for rk, rl, cls in NRUN:
                    v = nerd_find(rk, **kw)
                    items.append((rl, v, cls, None if rk == "warp" else nchip(v, w)))
                what = "training" if task == "train" else f"rollout, {b:,} envs"
                groups.append((f"{NMODEL[model]} {what}, {NPREC[prec]}", items))
    return groups


NERD_TRAIN_CHART = bars(nerd_groups("train", ("gpt", "lstm", "mlp"), (512,)), caption="NeRD training step times")
NERD_ROLL_CHART = bars(nerd_groups("infer", ("gpt",), (512, 4096)), caption="NeRD transformer rollout step times")
rows = []
for model in ("gpt", "lstm", "mlp"):
    for prec in ("fp32", "bf16"):
        for b in (512, 4096):
            kw = dict(model=model, task="infer", precision=prec, batch=b)
            vals = {rk: nerd_find(rk, **kw) for rk, _, _ in NRUN}
            best = min(v for k, v in vals.items() if k != "warp")
            rows.append([f"{NMODEL[model]}, {NPREC[prec]}, {b:,} envs"] + [f"{vals[rk]:.3f}" if vals[rk] < 1 else f"{vals[rk]:.2f}" for rk, _, _ in NRUN] + [f"{best / vals['warp']:.2f}×"])
NERD_ROLL_TABLE = table(["Rollout step (ms)", "Warp", "torch.compile + graph", "JAX (jit)", "PyTorch eager", "Warp vs fastest other"], rows, num_cols=(1, 2, 3, 4, 5))
NERD_GPT_X = [min(nerd_find(k, model="gpt", task="train", precision=p, batch=512) for k in ("torch-cg", "jax")) / nerd_find("warp", model="gpt", task="train", precision=p, batch=512) for p in ("fp32", "bf16")]
NERD_SDPA = [nerd_find("torch-cg-sdpa", model="gpt", task="train", precision=p, batch=512) for p in ("fp32", "bf16")]


def best_ratio(model, task, batches):
    out = []
    for p in ("fp32", "bf16"):
        for b in batches:
            kw = dict(model=model, task=task, precision=p, batch=b)
            out.append(min(nerd_find(k, **kw) for k in ("torch-cg", "jax", "torch-eager")) / nerd_find("warp", **kw))
    return out


NERD_ROLL = best_ratio("gpt", "infer", (512, 4096))
NERD_LSTM = best_ratio("lstm", "train", (512,))

NSEG = [
    ("GEMMs (cuBLASLt)", "seg1"),
    ("Attention (fused)", "seg2"),
    ("LayerNorm + residual", "seg3"),
    ("Adam, clipping and other", "seg4"),
    ("Exact GELU", "seg5"),
]


def nerd_cats(c):
    return {
        "GEMMs (cuBLASLt)": c["GEMMs (cuBLASLt)"] / 1000,
        "Attention (fused)": c["Attention"] / 1000,
        "LayerNorm + residual": c["LayerNorm + residual"] / 1000,
        "Adam, clipping and other": (c["Adam + clipping"] + c.get("Other", 0.0)) / 1000,
        "Exact GELU": c["GELU"] / 1000,
    }


NERD_STACK = stacked([(f"Warp, {lab}", nerd_cats(c)) for lab, c in nerd_prof.items()], NSEG, caption="Warp NeRD transformer training step by kernel family")
NERD_STACK_TABLE = table(
    ["Kernel family", *nerd_prof.keys()],
    [[esc(n)] + [f"{nerd_cats(c)[n]:.2f} ms" for c in nerd_prof.values()] for n, _ in NSEG],
    num_cols=(1, 2),
)
NERD_ATTN_TABLE = table(
    ["Attention kernel, 512 windows × 10 steps, 12 heads of 32", "FP32 forward", "FP32 backward", "BF16 forward", "BF16 backward"],
    [
        ["PyTorch <code>scaled_dot_product_attention</code> (layout copies included; backward column is forward + backward)", "411 µs", "2,214 µs", "220 µs", "1,951 µs"],
        ["Warp, one thread per query (first version)", "249 µs", "773 µs", "191 µs", "649 µs"],
        ["Warp, one warp per head, <code>wp.tile_sum</code> through shared memory (upstream behavior)", "121 µs", "274 µs", "100 µs", "131 µs"],
        ["Warp, one warp per head, <code>wp.tile_sum</code> with the one-warp shuffle path (this branch)", "<b>62 µs</b>", "<b>194 µs</b>", "<b>55 µs</b>", "<b>79 µs</b>"],
        ["For reference: hand-written warp shuffles", "58 µs", "190 µs", "49 µs", "74 µs"],
    ],
    num_cols=(1, 2, 3, 4),
)

# FlashNeRD throughput, log-log panels with per-point tooltips
FB = [16, 1024, 16384, 131072]


def flash_series(robot):
    out = {}
    for key, kw in (("Warp FlashNeRD", dict(model="flashnerd", runner="warp")), ("PyTorch FlashNeRD", dict(model="flashnerd", runner="torch-cg")),
                    ("Warp NeRD", dict(model="gpt", runner="warp")), ("PyTorch NeRD", dict(model="gpt", runner="torch-cg"))):
        rk = kw.pop("runner")
        pts = []
        for b in FB:
            v = nerd_find(rk, robot=robot, batch=b, task="infer", precision="fp16", **kw)
            if v:
                pts.append((b, b / v / 1e3, v))
        out[key] = pts
    return out


def loglog_panel(title, series):
    W, H, L, R, T, B = 480, 300, 58, 128, 16, 44
    ys = [v for pts in series.values() for _, v, _ in pts]
    ylo, yhi = math.floor(math.log10(min(ys))), math.ceil(math.log10(max(ys)))
    xlo, xhi = math.log10(FB[0]), math.log10(FB[-1])

    def sx(b):
        return L + (math.log10(b) - xlo) / (xhi - xlo) * (W - L - R)

    def sy(v):
        return T + (yhi - math.log10(v)) / (yhi - ylo) * (H - T - B)

    p = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='{esc(title)}'>"]
    for e in range(ylo, yhi + 1):
        y = sy(10**e)
        p.append(f"<line class='grid' x1='{L}' x2='{W - R}' y1='{y:.1f}' y2='{y:.1f}'/>")
        p.append(f"<text class='tick' x='{L - 7}' y='{y + 4:.1f}' text-anchor='end'>{10**e:g}</text>")
    for b in FB:
        p.append(f"<text class='tick' x='{sx(b):.1f}' y='{H - B + 18}' text-anchor='middle'>{b // 1024}k</text>" if b >= 1024 else f"<text class='tick' x='{sx(b):.1f}' y='{H - B + 18}' text-anchor='middle'>{b}</text>")
    p.append(f"<line class='axis' x1='{L}' x2='{W - R}' y1='{H - B}' y2='{H - B}'/>")
    p.append(f"<text class='atitle' x='{(L + W - R) / 2:.0f}' y='{H - 6}' text-anchor='middle'>environments, log scale</text>")
    p.append(f"<text class='atitle' x='14' y='{(T + H - B) / 2:.0f}' text-anchor='middle' transform='rotate(-90 14 {(T + H - B) / 2:.0f})'>million transitions per second</text>")
    ends = []
    for name, pts in series.items():
        cls = "warp" if name.startswith("Warp") else "torch"
        dash = " dash" if name.endswith("NeRD") and "Flash" not in name else ""
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(b):.1f},{sy(v):.1f}" for i, (b, v, _) in enumerate(pts))
        p.append(f"<path class='ln {cls}{dash}' d='{d}'/>")
        for b, v, ms in pts:
            tip = f"{name}, {b:,} envs: {v:.3g} M transitions/s ({ms:.3g} ms per step)"
            p.append(f"<circle class='mk {cls}' cx='{sx(b):.1f}' cy='{sy(v):.1f}' r='4.5' data-tip='{esc(tip)}'/>")
        ends.append([sy(pts[-1][1]), name])
    ends.sort()
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < 14:
            ends[i][0] = ends[i - 1][0] + 14
    for y, name in ends:
        p.append(f"<text class='endlabel' x='{W - R + 8}' y='{y + 4:.1f}'>{esc(name)}</text>")
    p.append("</svg>")
    return f"<figure class='spanel'><figcaption>{esc(title)}</figcaption>{''.join(p)}</figure>"


FLASH_S = {r: flash_series(r) for r in ("cartpole", "g1")}
FLASH_PANELS = loglog_panel("CartPole geometry, 2.7M parameters, FP16", FLASH_S["cartpole"]) + loglog_panel("G1 geometry, 10.7M parameters, FP16", FLASH_S["g1"])
rows = []
for robot, label in (("cartpole", "CartPole (2.7M)"), ("g1", "G1 (10.7M)")):
    s = FLASH_S[robot]
    for i, b in enumerate(FB):
        get = {k: next(x[2] for x in v if x[0] == b) for k, v in s.items()}
        wf, tf, wn, tn = get["Warp FlashNeRD"], get["PyTorch FlashNeRD"], get["Warp NeRD"], get["PyTorch NeRD"]
        f3 = lambda v: f"{v:.3f}" if v < 1 else (f"{v:.2f}" if v < 10 else (f"{v:.1f}" if v < 100 else f"{v:.0f}"))  # noqa: E731
        rows.append([label if i == 0 else "", f"{b:,}", f3(wf), f3(tf), f"{tf / wf:.2f}×", f3(wn), f3(tn), f"{wn / wf:.1f}×"])
FLASH_TABLE = table(
    ["Rollout step (ms)", "Envs", "Warp FlashNeRD", "PyTorch FlashNeRD", "Warp vs PyTorch", "Warp NeRD", "PyTorch NeRD", "Flash vs NeRD"],
    rows,
    num_cols=(1, 2, 3, 4, 5, 6, 7),
)
fl = {r: {b: (next(x[2] for x in FLASH_S[r]["PyTorch FlashNeRD"] if x[0] == b) / next(x[2] for x in FLASH_S[r]["Warp FlashNeRD"] if x[0] == b)) for b in FB} for r in FLASH_S}

# ---------------------------------------------------------------------------------------------------------------------
tpl = open(f"{HERE}/template.html").read()
repl = {
    "TENSOR_CHART": TENSOR_CHART,
    "PPO_CHART": PPO_CHART,
    "PPO_STACK": PPO_STACK,
    "PPO_CURVES": PPO_CURVES,
    "SAC_TF_CHART": SAC_TF_CHART,
    "SAC_BF_CHART": SAC_BF_CHART,
    "SAC_STACK": SAC_STACK,
    "SAC_CURVES": SAC_CURVES,
    "SETUP_TABLE": SETUP_TABLE,
    "FOOT": FOOT,
    "SAC_STACK_TABLE": SAC_STACK_TABLE,
    "FIRSTUSE_TABLE": FIRSTUSE_TABLE,
    "NERD_TRAIN_CHART": NERD_TRAIN_CHART,
    "NERD_ROLL_CHART": NERD_ROLL_CHART,
    "NERD_ROLL_TABLE": NERD_ROLL_TABLE,
    "NERD_STACK": NERD_STACK,
    "NERD_STACK_TABLE": NERD_STACK_TABLE,
    "NERD_ATTN_TABLE": NERD_ATTN_TABLE,
    "FLASH_PANELS": FLASH_PANELS,
    "FLASH_TABLE": FLASH_TABLE,
    "NERD_GPT_X_LO": f"{min(NERD_GPT_X):.2f}",
    "NERD_GPT_X_HI": f"{max(NERD_GPT_X):.2f}",
    "NERD_SDPA_FP32": f"{NERD_SDPA[0]:.1f}",
    "NERD_ROLL_LO": f"{min(NERD_ROLL):.2f}",
    "NERD_ROLL_HI": f"{max(NERD_ROLL):.2f}",
    "NERD_LSTM_LO": f"{min(NERD_LSTM):.2f}",
    "NERD_LSTM_HI": f"{max(NERD_LSTM):.2f}",
    "NERD_SDPA_BF16": f"{NERD_SDPA[1]:.1f}",
    "FL_CP_LO": f"{min(fl['cartpole'][b] for b in FB[1:]):.2f}",
    "FL_CP_HI": f"{max(fl['cartpole'][b] for b in FB[1:]):.2f}",
    "FL_G1_LO": f"{min(fl['g1'][b] for b in FB[1:]):.2f}",
    "FL_G1_HI": f"{max(fl['g1'][b] for b in FB[1:]):.2f}",
    "FL_CP_16": f"{1 / fl['cartpole'][16]:.2f}",
    "FL_G1_16": f"{fl['g1'][16]:.2f}",
    **LEGENDS,
    "SAC_W": f"{SAC_W:.1f}",
    "SAC_T_X": f"{SAC_T / SAC_W:.2f}",
    "SAC_J_X": f"{SAC_J / SAC_W:.2f}",
    "SAC_T": f"{SAC_T:.1f}",
    "SAC_J": f"{SAC_J:.1f}",
    "SAC_TF_W": f"{dt8['warp']['ms_per_iter']:.1f}",
    "SAC_TF_T": f"{dt8['torch compile+graph']['ms_per_iter']:.1f}",
    "SAC_TF_J": f"{dt8['jax']['ms_per_iter']:.1f}",
    "G1_1024_P": f"{G1_SPEEDUPS[1024][0]:.2f}",
    "G1_1024_L": f"{G1_SPEEDUPS[1024][1]:.2f}",
    "G1_4096_P": f"{G1_SPEEDUPS[4096][0]:.2f}",
    "G1_4096_L": f"{G1_SPEEDUPS[4096][1]:.2f}",
    "G1_ROLL": f"{g1_split['rollout_ms']:.0f}",
    "G1_UPD": f"{g1_split['update_ms']:.0f}",
    "TG1_COLL": f"{tg1_coll:.0f}",
    "TG1_LEARN": f"{tg1_learn:.0f}",
}
for k, v in repl.items():
    tpl = tpl.replace("{{" + k + "}}", v)
missing = [m for m in ("{{",) if m in tpl]
assert not missing, "unfilled placeholder"
open(OUT, "w").write(tpl)
print("written", OUT, len(tpl), "bytes")
