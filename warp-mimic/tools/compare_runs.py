"""Summarize training runs (train_log.csv and XMimic's eval_jax_r<reps>.csv) side by side, and write them as JSON.

    python3 tools/compare_runs.py runs/jax_full runs/warp_seq runs/warp_ovl --out runs/compare.json
"""

import argparse
import csv
import json
import os


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def summarize(run):
    log = read_csv(os.path.join(run, "train_log.csv"))
    its = [float(r["it_per_s"]) for r in log]
    out = {"run": run, "iterations": int(float(log[-1]["iteration"])), "train_min": float(log[-1]["wall_min"]),
           "it_per_s_mean": len(log) * 0 + (float(log[-1]["iteration"]) / (float(log[-1]["wall_min"]) * 60)),
           "it_per_s_first_1000": None, "curve": [{k: float(r[k]) for k in ("iteration", "wall_min", "ep_ret", "ep_len", "wm", "pi", "it_per_s")}
                                                   for r in log]}  # fmt: skip
    pre = [r for r in log if float(r["iteration"]) <= 1000]
    if pre:
        out["it_per_s_first_1000"] = float(pre[-1]["iteration"]) / (float(pre[-1]["wall_min"]) * 60)
    out["it_per_s_median_interval"] = sorted(its)[len(its) // 2]
    evals = [f for f in os.listdir(run) if f.startswith("eval_jax_r") and f.endswith(".csv")]
    if evals:
        ev = read_csv(os.path.join(run, sorted(evals)[-1]))
        out["eval"] = [{"iteration": int(r["iteration"]), "wall_min": float(r["train_wall_h"]) * 60, "norm_return": float(r["norm_return"]),
                        "n_failed": float(r["n_failed"])} for r in ev]  # fmt: skip
        rows = out["eval"]
        first = next((r for r in rows if r["norm_return"] >= 0.82), None)
        strict = [r["norm_return"] >= 0.82 and r["n_failed"] == 0 for r in rows]
        held = next((rows[i] for i in range(len(rows) - 2) if all(strict[i : i + 3])), None)
        out["first_082"] = first
        out["held3"] = held
        out["final"] = rows[-1]
        out["best"] = max(rows, key=lambda r: r["norm_return"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = [summarize(r) for r in a.runs]
    for r in res:
        line = (f"{r['run']:28s} {r['iterations']:5d} it in {r['train_min']:6.2f} min: {r['it_per_s_mean']:.2f} it/s "
                f"(first 1000: {r['it_per_s_first_1000'] or float('nan'):.2f})")
        if "eval" in r:
            f = r["first_082"]
            h = r["held3"]
            line += (f" | eval final {r['final']['norm_return']:.3f} ({r['final']['n_failed']:.2f} failed), best {r['best']['norm_return']:.3f}"
                     f" | first>=0.82 {f['wall_min']:.2f} min" if f else " | first>=0.82 --") + (
                     f" | held x3 {h['wall_min']:.2f} min (it {h['iteration']})" if h else " | held x3 --")  # fmt: skip
        print(line)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
