# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Render the report's subsection on newton-neural's FlashNeRD (RTX 4090 section) from the sweep and the curves.

    python report_section.py results/sweep_rtx4090.jsonl results/curves_bf16_muon_rtx4090.json > section.html
"""

from __future__ import annotations

import json
import sys

REPO = "https://github.com/eric-heiden/warp-rl-benchmarks"


def fmt(ms: float) -> str:
    return f"{ms:.3f}" if ms < 1 else (f"{ms:.2f}" if ms < 10 else f"{ms:.1f}")


def table(head: list[str], rows: list[list[str]], num_from: int = 0) -> str:
    def cls(i):
        return "num" if i >= num_from else ""

    h = "".join(f"<th class='{cls(i)}'>{c}</th>" for i, c in enumerate(head))
    b = "".join("<tr>" + "".join(f"<td class='{cls(i)}'>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<div class='tablewrap'><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"


def bold_min(values: list[float]) -> list[str]:
    best = min(v for v in values if v is not None)
    return ["–" if v is None else (f"<b>{fmt(v)}</b>" if v == best else fmt(v)) for v in values]


def main() -> None:
    recs = {json.loads(line)["cmd"]: json.loads(line) for line in open(sys.argv[1])}
    curves = json.load(open(sys.argv[2]))

    def ms(cmd):
        r = recs.get(cmd)
        return r["ms"] if r and "ms" in r else None

    step_rows, ratios = [], {"bf16": [], "fp32": []}
    for worlds in (16, 256, 1024, 4096, 16384, 65536):
        row = [f"{worlds:,}"]
        for dtype in ("bf16", "fp32"):
            common = f"--dtype {dtype} --worlds {worlds}"
            w = ms(f"step --impl warp {common}")
            t = ms(f"step --impl torch --mode compile+graph {common}")
            n = ms(f"step --impl newton --mode compile+graph {common}")
            ratios[dtype].append(t / w)
            row += [*bold_min([w, t, n]), f"{t / w:.2f}×"]
        step_rows.append(row)
    step_table = table(
        ["Worlds", "BF16: Warp", "PyTorch", "<code>NeRDStepper</code>", "Warp vs PyTorch",
         "FP32: Warp", "PyTorch", "<code>NeRDStepper</code>", "Warp vs PyTorch"],
        step_rows,
    )

    train_rows, train_ratios = [], []
    for label, dtype, windows, opt in (
        ("BF16, 2,048 windows, Muon", "bf16", 2048, "muon"),
        ("BF16, 256 windows, Muon", "bf16", 256, "muon"),
        ("BF16, 2,048 windows, AdamW", "bf16", 2048, "adamw"),
        ("FP32 (TF32 GEMMs), 2,048 windows, Muon", "fp32", 2048, "muon"),
    ):
        common = f"--dtype {dtype} --windows {windows} --optimizer {opt}"
        w = ms(f"train --impl warp {common}")
        c = ms(f"train --impl torch --mode compile {common}")
        g = ms(f"train --impl torch --mode compile+graph {common}")
        e = ms(f"train --impl torch --mode eager {common}")
        n = ms(f"train --impl newton --mode compile {common}")
        train_ratios.append((c / w, g / w, n / w))
        train_rows.append([label, *bold_min([w, c, g, n]), "–" if e is None else fmt(e), f"{g / w:.2f}×", f"{n / w:.2f}×"])
    train_table = table(
        ["Training step (ms)", "Warp", "PyTorch, compiled", "+ CUDA graph", "<code>LossOneStep</code>, compiled",
         "PyTorch eager", "Warp vs compiled + graph", "Warp vs <code>LossOneStep</code>"],
        train_rows,
        num_from=1,
    )

    def span(values):
        return f"{min(values):.2f}–{max(values):.2f}×"

    log = curves["log"]
    held = curves["held_out"]
    g_lo, g_hi = min(r[1] for r in train_ratios), max(r[1] for r in train_ratios)
    n_lo, n_hi = min(r[2] for r in train_ratios), max(r[2] for r in train_ratios)
    print(f"""      <h3>FlashNeRD of newton-neural: rollout and training</h3>
      <p>The FlashNeRD above is my reconstruction from the paper. <a href="https://github.com/newton-physics/newton-neural">newton-neural</a> now publishes FlashNeRD in PyTorch: parallel blocks of RMSNorm, one packed projection into the query heads, a single shared key and value head and the two halves of a SwiGLU feedforward, attention over a span of frames with a learned bias per head and lag, and a readout with a direct linear path. Its residual stream, norms, attention scores and outputs stay in FP32 under autocast. At inference it keeps a ring of the last <i>S</i> keys and values per world, where <i>S</i> is a block's span, and <code>NeRDStepper</code> compiles each step with <code>torch.compile</code> so that it can be replayed from a CUDA graph. Training uses <code>LossOneStep</code>, which <code>loss.compile()</code> compiles, with Muon for the hidden weight matrices and AdamW for the other parameters and a cosine schedule.</p>
      <p>I ported that network to Warp (<a href="{REPO}/tree/main/warp-flashnerd"><code>warp-flashnerd</code></a>), for the released Warp 1.20 with Warp NN's cuBLASLt GEMM (<code>warp_nn.linalg.gemm</code>): the rolling step and the whole training step, forward and backward pass, Muon or AdamW and the schedule, each replay as one CUDA graph. RMSNorm, the span attention with SwiGLU and their backward passes are fused kernels with one warp per frame (per world and head in the rolling step) and warp-shuffle reductions. The attention backward pass gathers the key and value gradients from the frames that attended to each key, so it needs no atomics. The rings, frame counts and FP32 residual stream follow newton-neural's layout. Against newton-neural's own modules, rolling steps and history through resets, the loss and every gradient agree to about 10⁻⁵ in FP32, and AdamW steps match. Muon orthogonalizes each update with a Newton–Schulz iteration in bfloat16 on both sides, which leaves 5–50% of a step to rounding; the Warp step is as close to a float64 Muon step as PyTorch's. Feature extraction and integration stay with the robot's system in PyTorch, so the Warp side starts from the system's features. These runs were made natively on Windows, after WSL was no longer available on this machine.</p>
    </div>
    {step_table}
    <div class="col">
      <p class="fignote">Milliseconds per rolling step for all worlds, BF16 and FP32, median of 5 groups of 50 steps, each configuration in its own process, PyTorch 2.14.1 with Triton for Windows. newton-neural's default FlashNeRD (8 heads of 64, SwiGLU of 1,024, four blocks over 4 frames) on the quadruped of its test fixtures (45 features, 36 outputs). PyTorch: the same work with newton-neural's modules, from features to denormalized outputs, compiled and replayed from a CUDA graph. <code>NeRDStepper</code>: newton-neural's deployment, which also computes the features from the frames, compiled and replayed from a CUDA graph.</p>
      <p>The rolling step ties compiled PyTorch up to 4,096 worlds ({span(ratios['bf16'][:4])} in BF16, {span(ratios['fp32'][:4])} in FP32) and is {span(ratios['bf16'][4:])} faster at 16,384 and 65,536 worlds in BF16 ({span(ratios['fp32'][4:])} in FP32). About two thirds of each step are the same cuBLASLt GEMMs on both sides, and compiled PyTorch fuses the remaining norms, attention and SwiGLU about as well as Warp's kernels. PyTorch eager takes {fmt(ms('step --impl torch --mode eager --dtype bf16 --worlds 1024'))} and {fmt(ms('step --impl torch --mode eager --dtype bf16 --worlds 16384'))} ms at 1,024 and 16,384 worlds in BF16.</p>
    </div>
    {train_table}
    <div class="col">
      <p class="fignote">Milliseconds per training step on windows of 32 frames, median of 5 groups of 20 steps, TF32 for FP32 matrix products as in newton-neural's training loop. PyTorch: the windowed network, <code>LossOneStep</code>'s masked error, <code>create_optimizer</code> and <code>CosineAnnealingLR</code> from features, compiled; "+ CUDA graph" also captures backward pass and optimizer. <code>LossOneStep</code>: newton-neural's loss with <code>loss.compile()</code>, including features and labels from the frames.</p>
      <p>Training is {g_lo:.2f}–{g_hi:.2f}× faster than the compiled and graph-captured PyTorch step and {n_lo:.2f}–{n_hi:.2f}× faster than newton-neural's compiled loss. Trained from the same initialization on the same batches of the driven pendulum trajectories of newton-neural's tests (the 8-joint arm, 512 windows, BF16, Muon, 1,000 steps), the two loss curves start at {log[0]['warp']:.4f} and end at {log[-1]['warp']:.5f} (Warp) and {log[-1]['torch']:.5f} (PyTorch), with held-out losses of {held['warp']:.4f} and {held['torch']:.4f}.</p>""")


if __name__ == "__main__":
    main()
