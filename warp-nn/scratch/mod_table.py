import json, sys, glob
d = json.load(open(sorted(glob.glob(sys.argv[1] + "/*.json"))[0]))
for x in d["results"]:
    for p in ("forward", "backward"):
        f = x["timings"].get(p)
        if not f: continue
        t, c = f["torch"]["median_us"], f["current"]["median_us"]
        bl = f.get("baseline", {}).get("median_us")
        print(f"{x['module']:18s} {x['batch_size']:6d} {p:8s} torch {t:9.1f}  warp-nn {c:9.1f} ({t/c:5.2f}x vs torch)" + (f"  develop {bl:9.1f} ({bl/c:6.2f}x vs develop)" if bl else ""))
