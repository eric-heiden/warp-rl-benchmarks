import json, sys, glob
d = json.load(open(sorted(glob.glob(sys.argv[1] + "/*.json"))[0]))
for x in d["results"]:
    f = x["timings"]["forward"]
    t, c = f["torch"]["median_us"], f["current"]["median_us"]
    extra = ""
    if "baseline" in f:
        extra = f"  baseline {f['baseline']['median_us']:8.1f} ({f['baseline']['median_us']/c:5.2f}x vs develop)"
    print(f"{x['module']:34s} {x['batch_size']:6d}  torch {t:8.1f}  warp-nn {c:8.1f}  ({t/c:5.2f}x vs torch){extra}")
