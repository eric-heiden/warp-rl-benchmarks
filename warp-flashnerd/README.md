# warp-flashnerd: the FlashNeRD of newton-neural in Warp

[newton-neural](https://github.com/newton-physics/newton-neural) (Apache-2.0) learns robot dynamics with FlashNeRD:
a `FlashNeRDNetwork` with the `BackboneFlash` backbone (parallel blocks of RMSNorm, one packed projection into the
query heads, a single key and value head and the gate and up halves of a SwiGLU, attention over a span of frames with a
learned bias per head and lag, one output projection) and a readout with a direct linear path. It deploys the network
with `NeRDStepper`, `torch.compile`d and safe to replay from a CUDA graph, and trains it with `LossOneStep` and
`create_optimizer` (Muon for the hidden weights, AdamW for the rest).

`warp_flashnerd` runs that network with Warp:

* `WarpFlashNeRD(nerd, dtype="bf16")` copies the parameters and the feature and output normalization of a
  newton-neural `FlashNeRD` (`store(nerd)` copies them back).
* `model.stepper(worlds)`: the rolling step of `FlashNeRD.predict` from the system's features, one CUDA graph per
  step. Its history has the layout of `FlashNeRD.history()`: one FP32 ring `[worlds, span, 2 * head_dim]` of keys and
  values per block, written at `step % span` before the attention reads it, and an int64 frame count per world;
  `reset(mask)` is `reset_history`.
* `model.trainer(windows, frames)`: forward pass over windows, `LossOneStep`'s masked error, backward pass, Muon or
  AdamW and an optional cosine schedule, one CUDA graph per training step.
* Precision as in newton-neural: with `"bf16"` or `"fp16"` the linear layers compute in 16 bits with FP32 accumulation
  (16-bit weight copies, as under `torch.autocast`), while the residual stream, the norms, attention scores, the ring,
  the outputs, the loss and the optimizer stay in FP32.
* Feature extraction, contact inputs and integration stay with the system in PyTorch: the stepper takes
  `nerd.system.features(frames)` and the trainer additionally `nerd.prediction.label(...)`. Contact injection
  (a `FlashNeRD` with a `contact_input`) raises `NotImplementedError`.

It runs with the released `warp-lang` (1.20). Linear layers are `warp_nn.linalg.gemm` calls (cuBLASLt, `../warp-nn`),
with the bias gradient fused into the weight-gradient GEMM. RMSNorm, the span attention with SwiGLU and their backward
passes are Warp kernels with one warp per row (per world and head in the rolling step) and warp-shuffle reductions;
the attention backward pass gathers the key and value gradients from the frames that attended to each key, so it needs
no atomics.

## Use

```bash
uv venv -p 3.12 && uv pip install -e ".[bench]"        # warp-lang, ../warp-nn[cublas], newton-neural, torch
uv pip install --reinstall-package torch "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130
```

```python
import warp as wp
from warp_flashnerd import WarpFlashNeRD

model = WarpFlashNeRD(nerd, dtype="bf16")              # nerd: a newton_neural.models.FlashNeRD on the GPU
stepper = model.stepper(worlds=4096)
stepper.x.assign(wp.from_torch(nerd.system.features(frames)))
prediction = wp.to_torch(stepper.step())                # as nerd.predict(frames, history)
```

## Tests

`python -m unittest warp_flashnerd.tests.test_warp_flashnerd` (CUDA; two geometries, the general and the vectorized
kernels) checks against newton-neural's own modules: rolling steps and the history through resets against
`FlashNeRD.predict` (to 2·10⁻⁴), a BF16 step against eager FP32 within `NeRDStepper`'s BF16 tolerance, the loss and every
gradient against `LossOneStep` with autograd (absolute and squared error, to about 10⁻⁵), three training steps against
`create_optimizer` (AdamW parameters within 5% of a step; Muon, whose Newton–Schulz iteration runs in bfloat16 on both
sides, as close to a float64 Muon step as PyTorch's), the BF16 loss against autocast, the parameter round trip and the
rejection of contact injection.

## Benchmarks

`benchmarks/bench.py` times one configuration per process; `benchmarks/sweep.py results/<name>.jsonl` runs them all;
`benchmarks/curves.py` trains Warp and newton-neural side by side; `benchmarks/profile_step.py` lists Warp's kernels.
The model is newton-neural's default `FlashNeRD` (8 heads of 64, SwiGLU of 1,024, four blocks over 4 frames, readout
of 256) on the quadruped of its test fixtures (45 features, 36 outputs). Three implementations:

* `warp`: this package, each step one CUDA graph.
* `torch`: the same work with newton-neural's modules (`FlashNeRDNetwork.step` from normalized features to denormalized
  outputs; for training the windowed network, `LossOneStep`'s masked error, `create_optimizer` and `CosineAnnealingLR`),
  eager, `torch.compile(fullgraph=True, dynamic=False)`, or compiled and replayed from a CUDA graph.
* `newton`: newton-neural's entry points, which also compute the system's features: `NeRDStepper.predict` (compiled,
  replayed from a CUDA graph) and `LossOneStep` compiled with `loss.compile()`.

## Results (GeForce RTX 4090, Windows 11, Warp 1.20.0, PyTorch 2.14.1+cu130, Triton for Windows 3.7)

`benchmarks/results/sweep_rtx4090.jsonl` (all configurations), `curves_bf16_muon_rtx4090.json` (training curves) and
`report_section.html` (rendered by `report_section.py`, the report's "FlashNeRD of newton-neural" subsection).
Milliseconds, median of 5 groups of 50 (step) or 20 (training) calls, each configuration in its own process; the
desktop GPU is shared with other applications.

| Rolling step, BF16 | 16 | 256 | 1,024 | 4,096 | 16,384 | 65,536 worlds |
|---|---|---|---|---|---|---|
| Warp | **0.074** | **0.111** | **0.230** | 0.780 | **2.99** | **12.4** |
| PyTorch, compiled + CUDA graph | 0.077 | 0.123 | 0.254 | **0.748** | 3.29 | 14.5 |
| `NeRDStepper` (+ features), compiled + CUDA graph | 0.097 | 0.138 | 0.263 | 0.778 | 3.32 | 13.8 |

FP32 ties compiled PyTorch up to 4,096 worlds (0.98–1.01×) and is 1.16–1.17× faster at 16,384 and 65,536 worlds.

| Training step, 32 frames | Warp | PyTorch compiled | + CUDA graph | `LossOneStep` compiled |
|---|---|---|---|---|
| BF16, 2,048 windows, Muon | **37.7** | 47.1 | 45.3 | 47.9 |
| BF16, 256 windows, Muon | **6.26** | 11.4 | 7.11 | 13.3 |
| BF16, 2,048 windows, AdamW | **36.2** | 45.5 | 48.3 | 48.4 |
| FP32 (TF32), 2,048 windows, Muon | **69.6** | 76.9 | 77.3 | 82.5 |

Trained side by side from the same initialization on the same batches (arm pendulum trajectories, 512 windows, BF16,
Muon, 1,000 steps), the losses go from 0.3942 to 0.00354 (Warp) and 0.00364 (newton-neural), held-out 0.0255 and
0.0264.

Where the rolling step's time goes (BF16, 4,096 worlds): about two thirds are the same cuBLASLt GEMMs on both sides
(`torch.profiler` lists the same kernels); the rest is a handful of memory-bound kernels on each side (norms,
attention, SwiGLU), which compiled PyTorch fuses about as well. `../gemm-fusion` measures what a fused SwiGLU GEMM would
save.
