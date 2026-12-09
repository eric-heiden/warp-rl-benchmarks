"""Merge benchmark_modules JSON reports: torch and develop from the first, warp-nn (current) from the last."""
import json, sys, glob, math
runs = [json.load(open(sorted(glob.glob(d + "/*.json"))[0])) for d in sys.argv[1:]]
def index(run):
    out = {}
    for x in run["results"]:
        for p in ("forward", "backward"):
            f = x["timings"].get(p) if x.get("timings") else None
            if f and "torch" in f and "current" in f:
                out[(x["module"], x["batch_size"], p)] = f
    return out
idx = [index(r) for r in runs]
rows = []
for key in idx[0]:
    f0 = idx[0][key]
    t = f0["torch"]["median_us"]
    dev = f0.get("baseline", {}).get("median_us")
    cur = [i[key]["current"]["median_us"] if key in i else float("nan") for i in idx]
    rows.append((key, t, dev, cur))
geo = {}
for (m, b, p), t, dev, cur in rows:
    c = cur[-1]
    print(f"{m:18s} {b:6d} {p:8s} torch {t:9.1f}  develop {dev if dev else float('nan'):9.1f}  " + "  ".join(f"{c_:9.1f}" for c_ in cur) + f"  vs torch {t / c:5.2f}x  vs develop {(dev or float('nan')) / c:6.2f}x")
    geo.setdefault(p, []).append(t / c)
for p, v in geo.items():
    v = [x for x in v if x == x]
    print(p, "geomean speedup vs torch:", math.exp(sum(math.log(x) for x in v) / len(v)), "n =", len(v))
