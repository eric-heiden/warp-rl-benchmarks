"""Kernel-time breakdown of the Warp transformer training step (nsys) -> results/profile.json (for bench/report.py)."""

import csv
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NSYS = os.environ.get("NSYS", shutil.which("nsys") or "nsys")  # Nsight Systems 2026.5.2 for the published profile
REPO = os.path.dirname(ROOT)
PY = os.environ.get("TORCH_PY", os.path.join(REPO, "mujoco_playground/.venv/bin/python"))
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [os.environ.get("WARP_PATH"), os.path.join(REPO, "warp-nn"), ROOT])))
TMP = sys.argv[1] if len(sys.argv) > 1 else "/tmp"
ITERS = 20
REPS = 1 + 1 + 5 + 5 * ITERS  # first call, graph launch after capture, warm-up, timed groups


def category(name):
    n = name.lower()
    if "gemm" in n or "cutlass" in n or "cublas" in n or "splitk" in n:
        return "GEMMs (cuBLASLt)"
    if n.startswith("_kernels__locals__"):
        return "Attention"
    if n.startswith("kernels__locals__"):
        return "LayerNorm + residual"
    if "gelu" in n:
        return "GELU"
    if "adam" in n or "sumsq" in n or "increment" in n:
        return "Adam + clipping"
    return "Other"


def profile(prec):
    rep = os.path.join(TMP, f"prof_gpt_{prec}")
    cmd = [PY, "bench/warp_nerd.py", "--model", "gpt", "--task", "train", "--precision", prec, "--iters", str(ITERS)]
    subprocess.run([NSYS, "profile", "--cuda-graph-trace=node", "-t", "cuda", "-o", rep, "-f", "true", *cmd], cwd=ROOT, env=ENV, capture_output=True, check=True)
    subprocess.run([NSYS, "stats", "--force-overwrite", "true", "--force-export", "true", "-r", "cuda_gpu_kern_sum", "-f", "csv", "-o", rep, rep + ".nsys-rep"], capture_output=True, check=True)
    rows = list(csv.reader(open(rep + "_cuda_gpu_kern_sum.csv")))
    i = next(k for k, r in enumerate(rows) if r and r[0].startswith("Time"))
    hdr = rows[i]
    cats = {}
    for r in rows[i + 1 :]:
        if len(r) != len(hdr):
            continue
        d = dict(zip(hdr, r))
        c = category(d["Name"])
        cats[c] = cats.get(c, 0.0) + float(d["Total Time (ns)"]) / REPS / 1e3
    return cats


def main():
    out = {"breakdown": {}}
    for prec, label in (("fp32", "FP32 / TF32"), ("bf16", "BF16 mixed")):
        out["breakdown"][label] = profile(prec)
    out["note"] = (
        "Kernel time summed per category over one training step (forward, backward, clipping and Adam), from nsys "
        "with CUDA-graph node tracing. Attention is forward + backward of all six blocks; LayerNorm includes the fused "
        "residual adds, the position-embedding gradient and the head kernels are in Other."
    )
    json.dump(out, open(os.path.join(ROOT, "results", "profile.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
