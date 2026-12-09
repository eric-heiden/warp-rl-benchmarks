import csv, sys
rows = list(csv.reader(open(sys.argv[1])))
hdr_i = next(i for i, r in enumerate(rows) if r and r[0].startswith("Time"))
hdr = rows[hdr_i]; rows = [dict(zip(hdr, r)) for r in rows[hdr_i + 1:] if len(r) == len(hdr)]
reps = float(sys.argv[2])
tot = sum(float(r["Total Time (ns)"]) for r in rows); n = sum(int(r["Instances"]) for r in rows)
print(f"kernel time per rep: {tot/reps/1000:.1f} us, kernels per rep {n/reps:.0f}")
for r in rows[: int(sys.argv[3]) if len(sys.argv) > 3 else 30]:
    print(f"{float(r['Total Time (ns)'])/reps/1000:8.1f} us {int(r['Instances'])/reps:6.1f}x avg {float(r['Avg (ns)'])/1000:6.2f}  {r['Name'][:95]}")
