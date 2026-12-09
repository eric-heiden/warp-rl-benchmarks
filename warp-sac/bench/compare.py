"""Run Warp, PyTorch and JAX SAC on the same configurations; record steady-state time per iteration."""
import json, os, re, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
WARP_PY = os.environ.get("TORCH_PY", os.path.join(REPO, "mujoco_playground/.venv/bin/python"))
JAX_PY = os.environ.get("JAX_PY", os.path.join(REPO, "env/jax-rl/bin/python"))
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [os.environ.get("WARP_PATH"), os.path.join(REPO, "warp-nn"), "."])))
CONFIGS = {
    "pendulum (1024 envs, batch 8192)": ["--envs", "1024", "--pendulums", "1", "--batch", "8192"],
    "12-pendulum (4096 envs, batch 8192)": ["--envs", "4096", "--pendulums", "12", "--batch", "8192"],
    "pendulum (1024 envs, batch 1024)": ["--envs", "1024", "--pendulums", "1", "--batch", "1024"],
}
RUNNERS = {
    "warp": [WARP_PY, "train.py"],
    "torch eager": [WARP_PY, "baselines/torch_sac.py", "--mode", "eager"],
    "torch compile+graph": [WARP_PY, "baselines/torch_sac.py", "--mode", "compile+graph"],
    "jax": [JAX_PY, "baselines/jax_sac.py"],
}


def run(cmd, iterations, log_every):
    t = time.perf_counter()
    out = subprocess.run(cmd + ["--iterations", str(iterations), "--log-every", str(log_every)], env=ENV,
                         capture_output=True, text=True, timeout=3600).stdout
    wall = time.perf_counter() - t
    rows = [l for l in out.splitlines() if l.startswith("iter")]
    ms = [float(re.search(r"([\d.]+) ms/iter", l).group(1)) for l in rows]
    rets = [float(re.search(r"return\s+(\S+)", l).group(1)) for l in rows]
    setup = re.search(r"setup \(.*?\) ([\d.]+) s", out)
    return {"ms_per_iter": ms[-1] if ms else None, "ms_series": ms, "returns": rets, "wall_s": wall,
            "setup_s": float(setup.group(1)) if setup else None, "log_tail": rows[-1] if rows else out[-500:]}


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "results/compare.json"
    only = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else None
    precision = sys.argv[3] if len(sys.argv) > 3 else "tf32"
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for cname, cargs in CONFIGS.items():
        for rname, rcmd in RUNNERS.items():
            if only and rname not in only:
                continue
            iterations = 1200 if rname == "jax" else 400  # JAX: ~75 s slow start after compilation
            r = run(rcmd + cargs + ["--precision", precision], iterations, 100)
            results.setdefault(cname, {})[rname] = r
            print(f"{cname:38s} {rname:22s} {r['ms_per_iter']} ms/iter  setup {r['setup_s']}  wall {r['wall_s']:.0f} s | {r['log_tail'][:80]}", flush=True)
            json.dump(results, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
