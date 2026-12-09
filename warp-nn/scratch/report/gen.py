"""Generate the Warp NN performance report page from the benchmark JSON files."""
import glob, html, json, math, sys

S = sys.argv[1]  # results directory (e.g. scratch/results)
OUT = sys.argv[2]
extra = json.load(open(sys.argv[3]))  # hand-measured workloads (Adam, VAE)


def load(d):
    f = sorted(glob.glob(f"{S}/{d}/*.json"))
    return json.load(open(f[0])) if f else {"results": [], "metadata": {}}


def index(run, impl):
    out = {}
    for x in run["results"]:
        for p in ("forward", "backward"):
            f = (x.get("timings") or {}).get(p)
            if f and impl in f:
                out[(x["module"], x["batch_size"], p)] = f[impl]["median_us"]
    return out


base = load("full")
dev, torch0 = index(base, "baseline"), index(base, "torch")
# Linear and MLP: develop numbers from the earlier run of unmodified warp-nn (the first full run lost them)
stock = load("stock118")
for k, v in index(stock, "current").items():
    dev.setdefault(k, v)
for k, v in index(stock, "torch").items():
    torch0.setdefault(k, v)
now, torch1 = {}, {}
for d in ("final_layers", "final_softmax", "final_rnn_fp32"):  # later runs override earlier ones
    r = load(d)
    now.update(index(r, "current")); torch1.update(index(r, "torch"))
newton = load("final_newton")
n_now, n_dev, n_torch = index(newton, "current"), index(newton, "baseline"), index(newton, "torch")
if not n_dev:  # unmodified warp-nn (develop) on the same Warp build, measured before this work
    n_dev = index(load("newton_base"), "current")
tf = load("final_tf32b") if glob.glob(f"{S}/final_tf32b/*.json") else load("final_tf32")
tf_now, tf_torch = index(tf, "current"), index(tf, "torch")


def fmt_us(v):
    if v is None or v != v:
        return "–"
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"


def chip(x):
    if x is None or x != x:
        return '<span class="chip na">–</span>'
    cls = "win" if x >= 1.05 else ("lose" if x < 0.95 else "par")
    return f'<span class="chip {cls}">{x:.2f}×</span>'


def geomean(v):
    v = [x for x in v if x and x == x and x > 0]
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else float("nan")


GROUPS = [
    ("Normalization", ["LayerNorm", "RMSNorm", "GroupNorm", "InstanceNorm", "BatchNorm"]),
    ("Recurrent", ["LSTM", "GRU", "RNN", "LSTMCell", "GRUCell", "RNNCell"]),
    ("Convolution and pooling", ["Conv1D", "Conv2D", "MaxPool1D", "MaxPool2D", "AvgPool1D", "AvgPool2D", "GlobalAvgPool", "GlobalMaxPool"]),
    ("Dense and other", ["Linear", "Sequential (MLP)", "Softmax", "LogSoftmax", "Dropout", "Flatten", "Identity"]),
]
BATCHES = [1, 4096, 32768]


def module_rows(mods):
    rows = []
    for m in mods:
        first = True
        for b in BATCHES:
            for p in ("forward", "backward"):
                k = (m, b, p)
                t = torch1.get(k, torch0.get(k)); d = dev.get(k); c = now.get(k)
                if t is None and c is None:
                    continue
                rows.append(
                    f"<tr><td class='mod'>{html.escape(m) if first else ''}</td><td class='num'>{b:,}</td><td>{p[:3]}</td>"
                    f"<td class='num'>{fmt_us(t)}</td><td class='num'>{fmt_us(d)}</td><td class='num strong'>{fmt_us(c)}</td>"
                    f"<td>{chip(t / c if t and c else None)}</td><td>{chip(d / c if d and c else None)}</td></tr>"
                )
                first = False
    return "\n".join(rows)


def summary():
    out = []
    mods = [m for _, ms in GROUPS for m in ms]
    for p in ("forward", "backward"):
        before = [torch0[k] / dev[k] for k in dev if k[0] in mods and k[2] == p and k in torch0]
        after = [torch1[k] / now[k] for k in now if k[0] in mods and k[2] == p and k in torch1]
        vs_dev = [dev[k] / now[k] for k in now if k in dev and k[0] in mods and k[2] == p]
        out.append((p, geomean(before), geomean(after), geomean(vs_dev), len(after)))
    return out


def newton_rows():
    rows = []
    names = []
    for (m, b, p) in n_now:
        if m not in names:
            names.append(m)
    for m in names:
        first = True
        for b in sorted({k[1] for k in n_now if k[0] == m}):
            k = (m, b, "forward")
            t, d, c = n_torch.get(k), n_dev.get(k), n_now.get(k)
            rows.append(
                f"<tr><td class='mod'>{html.escape(m) if first else ''}</td><td class='num'>{b:,}</td>"
                f"<td class='num'>{fmt_us(t)}</td><td class='num'>{fmt_us(d)}</td><td class='num strong'>{fmt_us(c)}</td>"
                f"<td>{chip(t / c if t and c else None)}</td><td>{chip(d / c if d and c else None)}</td></tr>"
            )
            first = False
    return "\n".join(rows)


def tf32_rows():
    rows = []
    for m in ["Linear", "Sequential (MLP)", "LSTM", "GRU", "RNN", "LSTMCell", "GRUCell", "RNNCell"]:
        first = True
        for b in [4096, 32768]:
            for p in ("forward", "backward"):
                k = (m, b, p)
                t, c, c32 = tf_torch.get(k), tf_now.get(k), now.get(k)
                if t is None or c is None:
                    continue
                rows.append(
                    f"<tr><td class='mod'>{html.escape(m) if first else ''}</td><td class='num'>{b:,}</td><td>{p[:3]}</td>"
                    f"<td class='num'>{fmt_us(t)}</td><td class='num'>{fmt_us(c32)}</td><td class='num strong'>{fmt_us(c)}</td>"
                    f"<td>{chip(t / c)}</td></tr>"
                )
                first = False
    return "\n".join(rows)


def extra_rows(key):
    rows = []
    for r in extra[key]:
        cells = "".join(f"<td class='num'>{fmt_us(v)}</td>" for v in r["values"])
        rows.append(f"<tr><td class='mod'>{html.escape(r['name'])}</td>{cells}<td>{chip(r.get('speedup'))}</td></tr>")
    return "\n".join(rows)


tpl = open(__file__.replace("gen.py", "template.html")).read()
summ = summary()
s_html = "".join(
    f"<div class='stat'><div class='label'>{p}</div><div class='big'>{a:.2f}×</div>"
    f"<div class='sub'>geomean vs PyTorch, was {b:.2f}× (develop); {v:.1f}× faster than develop</div></div>"
    for p, b, a, v, n in summ
)
meta = base["metadata"]
page = (tpl.replace("{{SUMMARY}}", s_html)
        .replace("{{GPU}}", html.escape(meta.get("gpu", "")))
        .replace("{{NEWTON}}", newton_rows())
        .replace("{{TF32}}", tf32_rows())
        .replace("{{ADAM}}", extra_rows("adam"))
        .replace("{{VAE}}", extra_rows("vae")))
for title, mods in GROUPS:
    page = page.replace("{{G:" + title + "}}", module_rows(mods))
open(OUT, "w").write(page)
print("written", OUT, [(p, round(b, 2), round(a, 2), round(v, 2), n) for p, b, a, v, n in summ])
