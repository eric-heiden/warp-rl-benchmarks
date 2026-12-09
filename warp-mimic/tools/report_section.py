"""Render the report section "Motion tracking against JAX" (HTML fragment) from runs/compare.json.

    python3 tools/report_section.py runs/compare.json out.html

The fragment uses the classes and chart conventions of the public report page (bars, line panels with data-chart).
"""

import html
import json
import sys

RUNS = [  # run directory, label, line class, bar class
    ("runs/jax_full", "XMimic (JAX)", "ln jax", "jax"),
    ("runs/warp_seq", "Warp, sequential", "ln warp", "warp"),
    ("runs/warp_ovl", "Warp, overlapped", "ln warp dash", "warplean"),
]
SHORT = {"runs/jax_full": "XMimic", "runs/warp_seq": "Warp seq", "runs/warp_ovl": "Warp ovl"}
# milliseconds per phase from tools/profile_warp.py and tools/profile_jax.py (runs/profile_*.txt|log)
PHASES = [
    ("One collection step (4,096 worlds, 4 physics substeps)", 17.05, 19.37),
    ("World model, 5 updates (8-step windows, batch 2,048)", 48.07, 58.53),
    ("Policy update (32 imagined steps, batch 2,048)", 96.52, 108.38),
    ("Critic fit (5 epochs × 4 minibatches)", 19.44, 19.79),
    ("Whole iteration (2.5 collection steps + learning)", 206.7, 216.62),
]


def bars(groups, label):
    out = [f"<div class='bars' role='figure' aria-label='{html.escape(label)}'>"]
    for title, rows, unit, fmt in groups:
        top = max(v for _, _, v in rows)
        out.append(f"<div class='bgroup'><div class='bglabel'>{html.escape(title)}</div>")
        base = rows[0][2]
        for name, cls, v in rows:
            chip = "" if v == base else f"<span class='chip'>{base / v:.2f}×</span>"
            tip = f"{name}: {fmt.format(v)} {unit}" + ("" if v == base else f" ({base / v:.2f}× vs {rows[0][0]})")
            out.append(f"<div class='brow' data-tip='{html.escape(tip)}'><div class='blabel'>{html.escape(name)}</div><div class='btrack'>"
                       f"<div class='bfill {cls}' style='width:{100 * v / top:.2f}%'></div></div><div class='bval'>{fmt.format(v)} {unit}{chip}</div></div>")  # fmt: skip
        out.append("</div>")
    out.append("</div>")
    return "".join(out)


def panel(title, series, xmin, xmax, xticks, ymin, ymax, yticks, xtitle, ytitle, yfmt, target=None):
    W, H, L, R, T, B = 480, 300, 58, 20, 16, 256
    sx = lambda x: L + (x - xmin) / (xmax - xmin) * (W - L - R)  # noqa: E731
    sy = lambda y: B - (min(max(y, ymin), ymax) - ymin) / (ymax - ymin) * (B - T)  # noqa: E731
    spec = {"geom": {"W": W, "L": L, "R": R, "xmin": xmin, "xmax": xmax}, "series": {n: pts for n, _, pts in series}}
    s = [f"<figure class='lpanel' data-chart='{html.escape(json.dumps(spec))}'><figcaption>{html.escape(title)}</figcaption>"
         f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='{html.escape(title)}'>"]  # fmt: skip
    for y in yticks:
        s.append(f"<line class='grid' x1='{L}' x2='{W - R}' y1='{sy(y):.1f}' y2='{sy(y):.1f}'/>"
                 f"<text class='tick' x='{L - 7}' y='{sy(y) + 4:.1f}' text-anchor='end'>{yfmt(y)}</text>")  # fmt: skip
    for x in xticks:
        s.append(f"<text class='tick' x='{sx(x):.1f}' y='274' text-anchor='middle'>{x:g}</text>")
    s.append(f"<line class='axis' x1='{L}' x2='{W - R}' y1='{B}' y2='{B}'/>")
    s.append(f"<text class='atitle' x='{(L + W - R) / 2:.0f}' y='294' text-anchor='middle'>{html.escape(xtitle)}</text>")
    s.append(f"<text class='atitle' x='14' y='{(T + B) / 2:.0f}' text-anchor='middle' transform='rotate(-90 14 {(T + B) / 2:.0f})'>{html.escape(ytitle)}</text>")
    if target is not None:
        s.append(f"<line class='tgt' x1='{L}' x2='{W - R}' y1='{sy(target):.1f}' y2='{sy(target):.1f}'/>"
                 f"<text class='tick' x='{W - R - 4}' y='{sy(target) + 15:.1f}' text-anchor='end'>target {target:g}</text>")  # fmt: skip
    for _, cls, pts in series:
        d = " ".join(("M" if i == 0 else "L") + f"{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts) if xmin <= x <= xmax)
        s.append(f"<path class='{cls}' d='{d}'/>")
    s.append(f"<line class='cross' x1='0' x2='0' y1='{T}' y2='{B}' visibility='hidden'/>"
             f"<rect class='hit' x='{L}' y='{T}' width='{W - L - R}' height='{B - T}'/></svg>"
             "<div class='readout'>Hover the chart for values.</div></figure>")  # fmt: skip
    return "".join(s)


def main():
    data = {d["run"]: d for d in json.load(open(sys.argv[1]))}
    jx, ws, wo = (data[r] for r, *_ in RUNS)
    t_bars = bars([("3,500 iterations, training clock", [(lab, bc, data[r]["train_min"]) for r, lab, _, bc in RUNS], "min", "{:.2f}")],
                  "Training time for 3,500 iterations")  # fmt: skip
    p_bars = bars([(t, [("XMimic (JAX)", "jax", j), ("Warp", "warp", w)], "ms", "{:.1f}") for t, w, j in PHASES], "Milliseconds per phase")
    ev = lambda key, xkey, lo=0.0: [(name, cls, [[round(e[xkey], 3), round(e[key], 4)] for e in data[r]["eval"] if e[xkey] >= lo])  # noqa: E731
                                    for r, _, cls, _ in RUNS for name in [SHORT[r]]]  # fmt: skip
    p1 = panel("Evaluation return vs training time", ev("norm_return", "wall_min"), 0, 14, [0, 2, 4, 6, 8, 10, 12, 14], 0, 0.9,
               [0, 0.2, 0.4, 0.6, 0.8], "training minutes", "normalized return", lambda y: f"{y:.1f}", target=0.82)  # fmt: skip
    p2 = panel("Evaluation return vs iteration", ev("norm_return", "iteration"), 0, 3500, [0, 1000, 2000, 3000], 0, 0.9,
               [0, 0.2, 0.4, 0.6, 0.8], "training iteration", "normalized return", lambda y: f"{y:.1f}", target=0.82)  # fmt: skip
    p3 = panel("Failed clips after 4 minutes", ev("n_failed", "wall_min", 4.0), 4, 14, [4, 6, 8, 10, 12, 14], 0, 4,
               [0, 1, 2, 3, 4], "training minutes", "failed clips of 40 (mean of 4)", lambda y: f"{y:g}")  # fmt: skip

    def row(name, f):
        return "<tr><td>" + name + "</td>" + "".join(f"<td class='num'>{f(d)}</td>" for d in (jx, ws, wo)) + "</tr>"

    table = ("<div class='tablewrap'><table><thead><tr><th></th><th class='num'>XMimic (JAX)</th><th class='num'>Warp, sequential</th>"
             "<th class='num'>Warp, overlapped</th></tr></thead><tbody>"
             + row("Training time, 3,500 iterations", lambda d: f"{d['train_min']:.2f} min")
             + row("Iterations per second: whole run / first 1,000", lambda d: f"{d['it_per_s_mean']:.2f} / {d['it_per_s_first_1000']:.2f}")
             + row("Final evaluation return", lambda d: f"{d['final']['norm_return']:.3f}")
             + row("First checkpoint with return ≥ 0.82", lambda d: f"{d['first_082']['wall_min']:.2f} min (it {d['first_082']['iteration']})")
             + row("Held ×3: ≥ 0.82, no clip failed, 3 checkpoints in a row", lambda d: f"{d['held3']['wall_min']:.2f} min (it {d['held3']['iteration']})")
             + "</tbody></table></div>")  # fmt: skip
    legend = ("<div class='legend'><span><i class='sw jax'></i>XMimic (JAX)</span><span><i class='sw warp'></i>Warp, sequential</span>"
              "<span><i class='sw warplean'></i>Warp, overlapped (dashed line)</span></div>")  # fmt: skip
    frag = SECTION.format(t_bars=t_bars, p_bars=p_bars, panels=p1 + p2 + p3, table=table, legend=legend,
                          speed=jx["train_min"] / wo["train_min"], speed_seq=jx["train_min"] / ws["train_min"])  # fmt: skip
    open(sys.argv[2], "w").write(frag)


SECTION = """  <section id="mimic">
    <div class="col">
      <h2>Motion tracking against JAX: XMimic in Warp</h2>
      <p>The trainers above are model-free. <a href="https://github.com/nico-bohlinger/xmimic">XMimic</a> (<a href="https://arxiv.org/abs/2611.20452">Bohlinger and Peters, 2026</a>) trains a Unitree G1 to track all 40 LAFAN1 motion clips with a world model, following <a href="https://github.com/HybridRobotics/supermimic">SuperMimic</a> through <a href="https://github.com/fuyichen0725/blinkmimic">BlinkMimic</a>. It fits a model of the robot to simulator data, then trains the policy by backpropagating through 32 steps imagined in that model. XMimic is BlinkMimic's trainer rebuilt in JAX: MuJoCo Warp through MJX, the replay buffer, three networks and their optimizers all run in one XLA program per 50 iterations. Its README reports it as the fastest of these implementations, 1.3× faster than BlinkMimic on one H100.</p>
      <p>I rewrote XMimic's single-GPU iteration in Warp with its published hyperparameters. Each iteration does the same work:</p>
      <ul class="plain">
        <li><b>Collection.</b> About 2.5 simulator steps of 4,096 worlds, each with per-world friction and torso center-of-mass offset, into a replay buffer, plus evaluation-guided reset sampling.</li>
        <li><b>World model.</b> Five updates on 8-step windows, batch 2,048, half of each batch mirrored left to right. LayerNorm + SiLU MLP, 2.3 M parameters.</li>
        <li><b>Policy.</b> One update through 32 imagined steps, batch 2,048: encoder and decoder ELU MLPs (9.1 M parameters), rewards from the G1's forward kinematics, and a learned critic for the tail.</li>
        <li><b>Critic.</b> A fit with GAE targets: 5 epochs × 4 minibatches.</li>
        <li><b>Optimizers and probes.</b> MuonAdam with bf16 Newton–Schulz iterations for the policy and world model, Adam for the critic. From iteration 1,000, probe sweeps over 1,489 extra worlds guide the reset distribution.</li>
      </ul>
      <p>In Warp:</p>
      <ul class="plain">
        <li><b>Simulation.</b> MuJoCo Warp is called directly.</li>
        <li><b>Task.</b> Observations, rewards, resets and the world model's state integration are Warp kernels. The forward kinematics are generated as unrolled Warp code, so Warp's autodiff carries the reward gradient through them.</li>
        <li><b>Networks.</b> Every layer is a bf16 <code>wp.gemm</code> with float32 accumulation. The bias is fused into the forward GEMM and the bias gradient into the backward one; the ELU is a <code>wp.func</code> activation, which runs as a generated kernel right after the GEMM.</li>
        <li><b>Backward pass.</b> The 32-step backward pass is recorded on a <code>wp.Tape</code>, with the weight gradients of all steps deferred into one GEMM per layer.</li>
        <li><b>CUDA graphs.</b> A collection step, the world-model updates, the policy update, the critic fit and the probe sweeps are each captured once; the host only replays them.</li>
      </ul>
      <p>The overlapped variant runs the critic fit and the probe sweeps on their own CUDA streams. The arithmetic is the same; only the scheduling changes. XMimic's README notes that XLA stream annotations crashed or ran slower when it tried the same on one GPU.</p>
    </div>
    <figure class="fig">
      <div class="figtitle">Training time, same iterations and evaluation</div>
      {t_bars}
      <p class="fignote">3,500 iterations of XMimic's default configuration, seed 0. Setup is excluded from both clocks, as XMimic does: XLA compilation for JAX, kernel loading and graph capture for Warp (4 s with a warm kernel cache). The warm-up collection is included. Warp is {speed_seq:.2f}× faster sequentially and {speed:.2f}× faster overlapped. Both use the same MuJoCo Warp 3.17 that XMimic pins, and Warp spends about 85% of each collection step in it.</p>
    </figure>
    {legend}
    <div class="lgrid">{panels}</div>
    <p class="note">XMimic's evaluator (4 replicas of the 40 clips without noise) scores every 100th checkpoint of all three runs. Per iteration the three curves agree: Warp learns what XMimic learns. Per minute, Warp gets there sooner. The right panel shows why one time-to-target number misleads. The held ×3 target needs three checkpoints in a row with no failed clip. Single-clip failures in one of the four replicas come and go in all three runs, and the overlapped run had a stretch of them between 8.4 and 9.9 minutes.</p>
    {table}
    <p class="note">One seed per variant. XMimic's README measures up to about a minute of seed-to-seed spread in the held ×3 time on an H100; this partition is about 2.5× slower. The first checkpoint above 0.82 and the training time are the stable comparisons; the held ×3 times would need several seeds per side.</p>
    <figure class="fig">
      <div class="figtitle">Where the time goes</div>
      <div class='legend'><span><i class='sw warp'></i>Warp</span><span><i class='sw jax'></i>XMimic (JAX)</span></div>
      {p_bars}
      <p class="fignote">Milliseconds per phase, steady state, from profiling scripts that replay each Warp graph and time XMimic's jitted phases with a donated carry. Warp is faster in every phase, taking 11–18% less time for collection, the world model and the policy update. XLA compiles the whole iteration into one program; Warp replays separate graphs, so its end-to-end lead (about 5% in this profile) is smaller than the per-phase gaps.</p>
    </figure>
    <div class="col">
      <h3>Checking that it is the same algorithm</h3>
      <p>Each piece was checked against XMimic's own JAX functions: simulator steps (also replayed from a CUDA graph), task kernels and their gradients, the imagined policy loss and its gradients through 32 steps, the world-model loss, five consecutive optimizer steps, the samplers, and the reset distribution. All agree to within bf16 rounding. A final check loads XMimic's state after 200 training iterations (replay buffer, networks, normalizers, optimizer states) and runs 40 iterations of learning without collection on both sides; the world-model loss and the imagined return then match (0.337 against 0.344, and 0.4858 against 0.4859).</p>
      <p>That last check found the one real bug, a Warp pitfall worth knowing. A <code>@wp.func</code> that calls <code>wp.randf(state)</code> on a state argument advances only its own copy, so the caller's next draw repeats the number. The replay sampler drew its time index and its world index that way, which tied them together. Every update then sampled the same 0.2% of the buffer: the world model overfit it, and learning was 1.7× slower per iteration, while every single-step check passed. Drawing in the kernel and passing the number into the function fixed it.</p>
      <p>One <code>wp.gemm</code> limit showed up as well: cuBLASLt has no bf16 GEMM with a float32 output for odd leading dimensions. The world model's 133 inputs, the 29 actions and the critic's single output are padded to multiples of 8 with zero weights.</p>
    </div>
  </section>
"""

if __name__ == "__main__":
    main()
