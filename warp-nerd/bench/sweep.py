"""Resumable benchmark sweep: runs every configuration in its own process and appends the JSON records to a file.

    python bench/sweep.py results/sweep.jsonl [--only train,infer,flash] [--dry]
"""

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
TORCH_PY = os.environ.get("TORCH_PY", os.path.join(REPO, "mujoco_playground/.venv/bin/python"))
JAX_PY = os.environ.get("JAX_PY", os.path.join(REPO, "env/jax-rl/bin/python"))
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [os.environ.get("WARP_PATH"), os.path.join(REPO, "warp-nn"), ROOT])), XLA_PYTHON_CLIENT_PREALLOCATE="false")


def configs(only):
    out = []
    groups = {}

    def add(group, py, script, **kw):
        args = []
        flags = {k: v for k, v in kw.items() if v is not None and v is not False}
        for k, v in flags.items():
            args += [f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)])
        groups.setdefault(group, []).append((group, py, script, args))

    if "train" in only:
        for model in ("gpt", "mlp", "lstm"):
            for prec in ("fp32", "bf16"):
                common = dict(model=model, task="train", precision=prec)
                add("train", TORCH_PY, "bench/warp_nerd.py", **common)
                add("train", TORCH_PY, "baselines/torch_nerd.py", mode="eager", **common)
                if model == "gpt":
                    add("train", TORCH_PY, "baselines/torch_nerd.py", mode="compile+graph", attn="sdpa", **common)
                    add("train", TORCH_PY, "baselines/torch_nerd.py", mode="compile+graph", attn="math", **common)
                else:
                    add("train", TORCH_PY, "baselines/torch_nerd.py", mode="compile+graph", **common)
                add("train", JAX_PY, "baselines/jax_nerd.py", **common)
    if "infer" in only:
        for model in ("gpt", "mlp", "lstm"):
            for prec in ("fp32", "bf16"):
                for batch in (512, 4096):
                    common = dict(model=model, task="infer", precision=prec, batch=batch)
                    add("infer", TORCH_PY, "bench/warp_nerd.py", opt=True, **common)
                    add("infer", TORCH_PY, "baselines/torch_nerd.py", mode="eager", **common)
                    add("infer", TORCH_PY, "baselines/torch_nerd.py", mode="compile+graph", opt=True,
                        attn="math" if model == "gpt" else None, **common)
                    add("infer", JAX_PY, "baselines/jax_nerd.py", opt=True, **common)
    if "flash" in only:
        for robot in ("cartpole", "g1"):
            for batch in (16, 1024, 16384, 131072):
                add("flash", TORCH_PY, "bench/warp_flash.py", robot=robot, batch=batch, precision="fp16")
                add("flash", TORCH_PY, "baselines/torch_flashnerd.py", robot=robot, batch=batch, precision="fp16")
                if batch in (16, 16384):
                    add("flash", TORCH_PY, "baselines/torch_flashnerd.py", robot=robot, batch=batch, precision="fp16",
                        compile_mode="max-autotune-no-cudagraphs")
                nerd = dict(model="gpt", task="infer", robot=robot, batch=batch, precision="fp16", opt=True)
                add("flash", TORCH_PY, "bench/warp_nerd.py", **nerd)
                add("flash", TORCH_PY, "baselines/torch_nerd.py", mode="compile+graph", attn="math", **nerd)
    for g in only:
        out += groups.get(g, [])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--only", default="train,infer,flash")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            done.add(json.loads(line)["cmd"])
    todo = configs(a.only.split(","))
    for i, (group, py, script, args) in enumerate(todo):
        cmd = " ".join([os.path.basename(script), *args])
        if cmd in done:
            continue
        print(f"[{i + 1}/{len(todo)}] {cmd}", flush=True)
        if a.dry:
            continue
        t0 = time.time()
        try:
            r = subprocess.run([py, script, *args], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=2400)
            lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
            rec = json.loads(lines[-1]) if lines else {"error": (r.stderr or r.stdout)[-2000:]}
        except subprocess.TimeoutExpired:
            rec = {"error": "timeout"}
        rec.update(group=group, cmd=cmd, wall_s=time.time() - t0)
        print("   ", {k: rec.get(k) for k in ("framework", "mode", "ms", "error")}, flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
