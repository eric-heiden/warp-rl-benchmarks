"""Parse RSL-RL console logs into per-iteration records."""
import json, re, sys
recs, cur = [], {}
for line in open(sys.argv[1]):
    line = re.sub(r"\x1b\[[0-9;]*m", "", line)
    m = re.search(r"Learning iteration (\d+)/(\d+)", line)
    if m:
        if cur: recs.append(cur)
        cur = {"it": int(m.group(1)) + 1}
        continue
    for key, pat in [("collection_s", r"Collection time:\s*([\d.]+)s"), ("learning_s", r"Learning time:\s*([\d.]+)s"),
                     ("iteration_s", r"Iteration time:\s*([\d.]+)s"), ("mean_reward", r"Mean reward:\s*(-?[\d.]+)"),
                     ("mean_episode_length", r"Mean episode length:\s*([\d.]+)"), ("action_std", r"Mean action std:\s*([\d.]+)"),
                     ("sps", r"Steps per second:\s*(\d+)")]:
        m = re.search(pat, line)
        if m: cur[key] = float(m.group(1))
if cur: recs.append(cur)
json.dump(recs, open(sys.argv[2], "w"), indent=0)
tail = recs[len(recs)//2:]
f = lambda k: sum(r[k] for r in tail if k in r) / max(1, sum(1 for r in tail if k in r))
print(f"{sys.argv[1]}: {len(recs)} iters; steady-state (2nd half) iteration {f('collection_s')+f('learning_s'):.4f}s collection {f('collection_s'):.4f}s learning {f('learning_s'):.4f}s; final reward {recs[-1].get('mean_reward')}")
