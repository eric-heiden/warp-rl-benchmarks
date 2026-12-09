"""Generate the RTX 4090 section of the public report (an HTML fragment) from the measured results.

    python gen_rtx4090.py <out.html>

Reads the RTX 4090 results (``results/rtx4090`` of each project, ``warp-tensor-bench/results_rtx4090``) and, for the
comparison column, the results of the RTX PRO 6000 MIG partition that the rest of the report shows.
"""

import html
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SAC = f"{ROOT}/warp-sac/results"
PPO = f"{ROOT}/warp-playground/results"
TENSOR = f"{ROOT}/warp-tensor-bench/results_rtx4090"
NERD = f"{ROOT}/warp-nerd/results"
esc = html.escape


def load(path, default=None):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return default


def fmt(v, digits=None):
    if v is None:
        return "–"
    if digits is not None:
        return f"{v:,.{digits}f}"
    if v >= 100:
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:.1f}"
    if v >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def ratio(a, b):
    """``a / b`` as a speedup label, or a dash."""
    return "–" if a is None or b is None else f"{a / b:.2f}×"


def table(head, rows, num_cols=()):
    out = ["<div class='tablewrap'><table><thead><tr>"]
    out += [f"<th class='{'num' if i in num_cols else ''}'>{h}</th>" for i, h in enumerate(head)]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>" + "".join(f"<td class='{'num' if i in num_cols else ''}'>{c}</td>" for i, c in enumerate(r)) + "</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


# -- tensor workloads ------------------------------------------------------------------------------------------------

torch_t = {}
for line in open(f"{TENSOR}/torch.log"):
    m = re.match(r"^(\w+) (\{.*\})$", line.strip())
    if m:
        torch_t[m.group(1)] = eval(m.group(2))  # noqa: S307 (our own log)


def grab(name, pattern, group=1):
    try:
        text = open(f"{TENSOR}/{name}").read()
    except OSError:
        return None
    m = re.findall(pattern, text)
    if not m:
        return None
    v = m[0] if isinstance(m[0], str) else m[0][group - 1]
    return float(v)


rl_mlp = load(f"{TENSOR}/warp_rl_mlp.json", {})
warp_t = {
    "gemm_4096_fp32": grab("probe_gemm.log", r"4096 4096 4096 fp32 warp ([\d.]+)"),
    "gemm_4096_tf32": grab("probe_gemm.log", r"4096 4096 4096 tf32 warp ([\d.]+)"),
    "ew_chain_64M": grab("probe_ew.log", r"map\s+([\d.]+)"),
    "ln_softmax_16kx1k": min(float(x) for x in re.findall(r"us ([\d.]+)", open(f"{TENSOR}/probe_lnsm2.log").read())),
    "mlp_big_train": grab("probe_mlp_big.log", r"tf32 False fused False step us ([\d.]+)"),
    "rl_policy_train": rl_mlp.get("rl_policy_train"),
    "rl_policy_fwd": rl_mlp.get("rl_policy_fwd"),
    "rl_policy_small": rl_mlp.get("rl_policy_small"),
    "actuator_net_fwd": min(float(x) for x in re.findall(r"TM \d+ err \S+ us ([\d.]+)", open(f"{TENSOR}/probe_tile_mlp.log").read())),
}
# Warp vs torch.compile + graph on the MIG partition (the report's tensor figure)
MIG_TENSOR = {
    "gemm_4096_fp32": 7222 / 7268,
    "gemm_4096_tf32": 2852 / 2861,
    "ew_chain_64M": 3572 / 3575,
    "ln_softmax_16kx1k": 366 / 366,
    "mlp_big_train": 9667 / 9520,
    "rl_policy_train": 527 / 463,
    "rl_policy_fwd": 150 / 157,
    "rl_policy_small": 20.5 / 19.3,
    "actuator_net_fwd": 55.6 / 36.9,
}
TNAMES = [
    ("gemm_4096_fp32", "GEMM 4096³, FP32"),
    ("gemm_4096_tf32", "GEMM 4096³, TF32"),
    ("ew_chain_64M", "Element-wise chain, 64M elements"),
    ("ln_softmax_16kx1k", "LayerNorm + softmax, 16k × 1k"),
    ("mlp_big_train", "Large MLP training step, 8192 × 1024³"),
    ("rl_policy_train", "RL policy training step, 4096 × [64, 512, 256, 128, 24]"),
    ("rl_policy_fwd", "RL policy forward, 4096 × [64, 512, 256, 128, 24]"),
    ("rl_policy_small", "Small policy forward, 1024 × [48, 128, 128, 12]"),
    ("actuator_net_fwd", "Actuator network forward, 49152 × [6, 32, 32, 1]"),
]
rows = []
for key, label in TNAMES:
    t = torch_t.get(key, {})
    w = warp_t.get(key)
    rows.append([label, fmt(t.get("eager_graph")), fmt(t.get("compile_graph")), f"<b>{fmt(w)}</b>", ratio(t.get("compile_graph"), w), f"{MIG_TENSOR[key]:.2f}×"])
TENSOR_TABLE = table(
    ["Workload (µs per call)", "PyTorch eager + graph", "torch.compile + graph", "Warp", "Warp vs compile", "Same, MIG partition"],
    rows,
    num_cols=(1, 2, 3, 4, 5),
)

# -- PPO ---------------------------------------------------------------------------------------------------------------


def warp_ppo(name):
    d = load(f"{PPO}/rtx4090/{name}.json")
    return d["summary"]["iteration_ms"] if d else None


def torch_ppo(name, skip=4):
    d = load(f"{PPO}/rtx4090/{name}.json")
    if not d:
        return None
    its = sorted(r["iteration_s"] * 1000 for r in d[skip:] if "iteration_s" in r)
    return its[len(its) // 2] if its else None


def mig_g1(n, mode):
    d = load(f"{HERE}/data/g1/warp_g1_n{n}_{mode}.json")
    return d["summary"]["iteration_ms"] if d else None


def mig_torch_g1(n):
    d = load(f"{PPO}/torch_g1_n{n}.json")
    its = sorted(r["iteration_s"] * 1000 for r in d[4:])
    return its[len(its) // 2]


PPO_ROWS = [
    ("Cartpole balance, 4,096 envs", "torch_cartpole", "warp_cartpole_parity", "warp_cartpole_kinematics", "warp_cartpole_lean", (117, 59.3)),
    ("SO101 pick cube, 8,192 envs, early training", "torch_pick", "warp_pick_parity", "warp_pick_kinematics", "warp_pick_lean", (822, 593)),
]
for n in (1024, 2048, 4096):
    PPO_ROWS.append((f"G1 whole-body tracking, {n:,} envs", f"torch_g1_n{n}", f"warp_g1_n{n}_parity", f"warp_g1_n{n}_kinematics", f"warp_g1_n{n}_lean", (mig_torch_g1(n), mig_g1(n, "full"))))
rows = []
for label, tname, parity, kin, lean, (mig_t, mig_w) in PPO_ROWS:
    t, p, k, l = torch_ppo(tname), warp_ppo(parity), warp_ppo(kin), warp_ppo(lean)
    rows.append([label, fmt(t), f"<b>{fmt(p)}</b>", fmt(k), ratio(t, p), ratio(t, k), ratio(mig_t, mig_w)])
PPO_TABLE = table(
    ["PPO iteration (ms)", "PyTorch (RSL-RL)", "Warp, parity", "Warp, lean reset", "Parity vs PyTorch", "Lean vs PyTorch", "Parity vs PyTorch, MIG partition"],
    rows,
    num_cols=(1, 2, 3, 4, 5, 6),
)
PDL = {
    "cartpole": (warp_ppo("warp_cartpole_parity"), warp_ppo("warp_cartpole_parity_pdl")),
    "cartpole_lean": (warp_ppo("warp_cartpole_kinematics"), warp_ppo("warp_cartpole_lean"), warp_ppo("warp_cartpole_lean_fixed")),
    "pick_lean": (warp_ppo("warp_pick_kinematics"), warp_ppo("warp_pick_lean")),
    "g1_lean": [(warp_ppo(f"warp_g1_n{n}_kinematics"), warp_ppo(f"warp_g1_n{n}_lean")) for n in (1024, 2048, 4096)],
}

# -- SAC ---------------------------------------------------------------------------------------------------------------

SAC_CFG = [
    ("pendulum (1024 envs, batch 8192)", "1 pendulum per env, 1,024 envs, batch 8,192"),
    ("12-pendulum (4096 envs, batch 8192)", "12 pendulums per env, 4,096 envs, batch 8,192"),
    ("pendulum (1024 envs, batch 1024)", "1 pendulum per env, 1,024 envs, batch 1,024"),
]
rows = []
for prec, plabel in (("tf32", "TF32"), ("bf16", "bf16 mixed")):
    new = load(f"{SAC}/rtx4090/compare_{prec}.json", {})
    old = load(f"{SAC}/compare_{prec}.json", {})
    for key, label in SAC_CFG:
        r = {k: v["ms_per_iter"] for k, v in new.get(key, {}).items()}
        o = {k: v["ms_per_iter"] for k, v in old.get(key, {}).items()}
        w = r.get("warp")
        rows.append(
            [
                f"{label}, {plabel}",
                f"<b>{fmt(w)}</b>",
                fmt(r.get("torch compile+graph")),
                fmt(r.get("jax")),
                fmt(r.get("torch eager")),
                ratio(r.get("torch compile+graph"), w),
                ratio(r.get("jax"), w),
                f"{ratio(o.get('torch compile+graph'), o.get('warp'))} / {ratio(o.get('jax'), o.get('warp'))}",
            ]
        )
SAC_TABLE = table(
    ["SAC iteration (ms)", "Warp", "torch.compile + graph", "JAX (jit)", "PyTorch eager", "Warp vs compile", "Warp vs JAX", "Same two, MIG partition"],
    rows,
    num_cols=(1, 2, 3, 4, 5, 6, 7),
)

# -- NeRD --------------------------------------------------------------------------------------------------------------


def nerd_records(path):
    try:
        recs = [json.loads(line) for line in open(path)]
    except OSError:
        return []
    return [r for r in recs if "ms" in r]


def nerd_runner(r):
    if r["framework"] in ("warp", "jax"):
        return r["framework"]
    mode = r.get("mode", "")
    if mode.startswith("compile+graph"):
        if "max-autotune" in mode:
            return "torch-ma"
        return "torch-cg-sdpa" if (r.get("attn") == "sdpa" and r.get("model") == "gpt") else "torch-cg"
    return "torch-eager"


def finder(recs):
    def find(runner, **kw):
        out = [r for r in recs if nerd_runner(r) == runner and all(r.get(k) == v for k, v in kw.items())]
        return out[-1]["ms"] if out else None

    return find


new_find = finder(nerd_records(f"{NERD}/rtx4090/sweep.jsonl"))
old_find = finder(nerd_records(f"{NERD}/sweep.jsonl"))
NMODEL = {"gpt": "Transformer", "lstm": "LSTM", "mlp": "MLP"}
NPREC = {"fp32": "FP32 / TF32", "bf16": "BF16 mixed"}


def best_other(find, **kw):
    vals = [find(k, **kw) for k in ("torch-cg", "jax")]
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None


rows = []
for task, batches in (("train", (None,)), ("infer", (512, 4096))):
    for model in ("gpt", "lstm", "mlp"):
        for prec in ("fp32", "bf16"):
            for b in batches:
                kw = dict(model=model, task=task, precision=prec)
                if b is not None:
                    kw["batch"] = b
                vals = [new_find(k, **kw) for k in ("warp", "torch-cg", "jax", "torch-eager")]
                what = "training" if task == "train" else f"rollout, {b:,} envs"
                rows.append(
                    [f"{NMODEL[model]} {what}, {NPREC[prec]}"]
                    + [f"<b>{fmt(vals[0])}</b>"]
                    + [fmt(v) for v in vals[1:]]
                    + [ratio(best_other(new_find, **kw), vals[0]), ratio(best_other(old_find, **kw), old_find("warp", **kw))]
                )
NERD_TABLE = table(
    ["NeRD step (ms)", "Warp", "torch.compile + graph", "JAX (jit)", "PyTorch eager", "Warp vs faster of compile and JAX", "Same, MIG partition"],
    rows,
    num_cols=(1, 2, 3, 4, 5, 6),
)
rows = []
for robot, rlabel in (("cartpole", "CartPole (2.7M)"), ("g1", "G1 (10.7M)")):
    for b in (16, 1024, 16384, 131072):
        kw = dict(model="flashnerd", task="infer", robot=robot, batch=b, precision="fp16")
        w, t = new_find("warp", **kw), new_find("torch-cg", **kw)
        ow, ot = old_find("warp", **kw), old_find("torch-cg", **kw)
        gw = new_find("warp", model="gpt", task="infer", robot=robot, batch=b, precision="fp16")
        rows.append([rlabel if b == 16 else "", f"{b:,}", f"<b>{fmt(w)}</b>", fmt(t), ratio(t, w), ratio(ot, ow), ratio(gw, w)])
FLASH_TABLE = table(
    ["FlashNeRD rollout step (ms)", "Envs", "Warp", "torch.compile + graph", "Warp vs PyTorch", "Same, MIG partition", "Flash vs NeRD (Warp)"],
    rows,
    num_cols=(1, 2, 3, 4, 5, 6),
)

fragment = {
    "TENSOR_TABLE": TENSOR_TABLE,
    "PPO_TABLE": PPO_TABLE,
    "SAC_TABLE": SAC_TABLE,
    "NERD_TABLE": NERD_TABLE,
    "FLASH_TABLE": FLASH_TABLE,
    "PDL": PDL,
}
out = sys.argv[1]
json.dump({k: v for k, v in fragment.items()}, open(out, "w"), indent=1)
print({k: (v if k == "PDL" else len(v)) for k, v in fragment.items()})
