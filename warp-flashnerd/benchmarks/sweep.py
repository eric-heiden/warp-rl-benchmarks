# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Run every configuration of ``bench.py`` in its own process and append the records to a JSON-lines file.
Resumable: configurations already in the file are skipped.

    python sweep.py results/sweep_rtx4090.jsonl [--only step,train]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def configs(only: set[str]) -> list[list[str]]:
    out = []
    if "step" in only:
        for dtype in ("bf16", "fp32"):
            for worlds in (16, 256, 1024, 4096, 16384, 65536):
                common = ["--dtype", dtype, "--worlds", str(worlds)]
                out.append(["step", "--impl", "warp", *common])
                out.append(["step", "--impl", "torch", "--mode", "compile+graph", *common])
                out.append(["step", "--impl", "newton", "--mode", "compile+graph", *common])
                if worlds in (1024, 16384):
                    out.append(["step", "--impl", "torch", "--mode", "eager", *common])
    if "train" in only:
        for dtype, windows, optimizer in (
            ("bf16", 2048, "muon"),
            ("bf16", 256, "muon"),
            ("bf16", 2048, "adamw"),
            ("fp32", 2048, "muon"),
        ):
            common = ["--dtype", dtype, "--windows", str(windows), "--optimizer", optimizer]
            out.append(["train", "--impl", "warp", *common])
            for mode in ("compile", "compile+graph", "eager"):
                if mode == "eager" and (dtype, windows, optimizer) != ("bf16", 2048, "muon"):
                    continue
                out.append(["train", "--impl", "torch", "--mode", mode, *common])
            out.append(["train", "--impl", "newton", "--mode", "compile", *common])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--only", default="step,train")
    a = p.parse_args()
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(line)["cmd"] for line in open(a.out)}
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [ROOT, os.environ.get("PYTHONPATH")])))
    todo = configs(set(a.only.split(",")))
    for i, args in enumerate(todo):
        cmd = " ".join(args)
        if cmd in done:
            continue
        print(f"[{i + 1}/{len(todo)}] {cmd}", flush=True)
        t0 = time.time()
        try:
            r = subprocess.run(
                [sys.executable, "bench.py", *args], cwd=HERE, env=env, capture_output=True, text=True, timeout=1800
            )
            lines = [line for line in r.stdout.splitlines() if line.startswith("{")]
            rec = json.loads(lines[-1]) if lines else {"error": (r.stderr or r.stdout)[-2000:]}
        except subprocess.TimeoutExpired:
            rec = {"error": "timeout"}
        rec.update(cmd=cmd, wall_s=time.time() - t0)
        print("   ", {k: rec.get(k) for k in ("impl", "mode", "ms", "error")}, flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
