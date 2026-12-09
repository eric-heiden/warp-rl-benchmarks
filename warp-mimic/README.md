# WarpMimic: XMimic's world-model motion tracker with Warp for everything

[XMimic](https://github.com/nico-bohlinger/xmimic) trains a Unitree G1 policy that tracks all 40 LAFAN1 clips the
SuperMimic way (via BlinkMimic): fit a world model of the robot on simulator data, then improve the policy by
backpropagating through 32-step rollouts imagined in that model. XMimic does everything in JAX: MuJoCo Warp through
MJX, the replay buffer, the world model, the policy and the critic, with 50 iterations per compiled XLA program.

`warpmimic/` is the same algorithm (XMimic's 1-GPU iteration with its published hyperparameters) in Warp:

- **Simulation**: MuJoCo Warp called directly (per-world friction and torso CoM as batched model fields).
- **Task**: observations, goals, rewards, terminations, the world model's state integration, and the evaluation-guided
  probe sweeps are Warp kernels. The G1's forward kinematics are generated as unrolled Warp code
  (`warpmimic/gen_kin.py`), so Warp's autodiff differentiates the reward and critic features through them.
- **Networks**: bf16 GEMMs with float32 accumulation via `warp_nn.linalg.gemm` (cuBLASLt), with bias epilogues, ELU as a
  separate Warp kernel after the GEMM, and `bias_grad` for bias gradients. LayerNorm is a fused tile kernel. Backward passes are
  recorded on a `wp.Tape`: `record_func` for the MLP layers, generated adjoints for everything else. Weight gradients
  of the 32-step decoder are deferred into one GEMM per layer. MuonAdam runs Newton–Schulz with batched GEMMs.
- **Graphs**: one collection step, the world-model updates, the policy update, the critic fit and the probe-sweep
  pieces are each captured once as CUDA graphs; the host only replays them. With `--overlap 1`, the critic fit (which
  only the next policy update reads) and the probe sweeps (which only touch probe worlds) run on their own streams.
  The arithmetic is identical; only the scheduling changes.

## Layout

```
warpmimic/        the Warp trainer (trainer.py, nn.py, mdp.py, mdp_diff.py, mdp_return.py, sampling.py, probes.py)
train_warp.py     entry point; every option of XMimic's config.py is a flag, plus --overlap 0|1 and --no_graph
tools/            data export from XMimic, JAX reference values, profilers (Warp and JAX), run comparison
tests/            kernel checks against XMimic's JAX functions, MLP/Muon checks against float64 NumPy
third_party/      xmimic, blinkmimic, instantTrack, supermimic (git clones, not committed)
runs/             training logs and evaluation CSVs of the runs below (checkpoints not committed)
```

## Setup

```bash
git clone https://github.com/nico-bohlinger/xmimic third_party/xmimic
(cd third_party/xmimic && bash tools/download_data.sh)
uv venv -p 3.11 .venv-jax && VIRTUAL_ENV=.venv-jax uv pip install -r third_party/xmimic/requirements.txt
uv venv -p 3.11 .venv-warp && VIRTUAL_ENV=.venv-warp uv pip install numpy mujoco==3.17.0 "nvidia-cublas>=13"
VIRTUAL_ENV=.venv-warp uv pip install --no-deps mujoco-warp==3.17.0 absl-py etils
# Warp: the released warp-lang with ../warp-nn's cuBLASLt GEMM. The results below were measured with the
# eric/warp-tensor branch (../warp/patches), whose wp.gemm makes the same cuBLASLt calls.
VIRTUAL_ENV=.venv-warp uv pip install "warp-lang>=1.20" -e ../warp-nn
JAX_PLATFORMS=cpu .venv-jax/bin/python tools/export_xmimic_data.py data/xmimic_g1.npz
.venv-warp/bin/python -m warpmimic.gen_kin data/xmimic_g1.npz
```

## Run

```bash
.venv-warp/bin/python train_warp.py --log_dir runs/warp --overlap 1
(cd third_party/xmimic && ../../.venv-jax/bin/python train.py --log_dir ../../runs/jax)
(cd third_party/xmimic && ../../.venv-jax/bin/python -m xmimic.evaluate ../../runs/warp)   # XMimic's evaluator
python3 tools/compare_runs.py runs/jax runs/warp
```

JAX preallocates 90% of the GPU's memory: run one trainer at a time.

## Results

One MIG 1g.24gb partition of an RTX PRO 6000 Blackwell Server Edition (46 SMs), seed 0, 3,500 iterations, XMimic's
default configuration. Setup (XLA compilation, Warp kernel loading and graph capture) is excluded from the training
clock on both sides, as XMimic does; the warm-up collection is included. Checkpoints every 100 iterations scored by
XMimic's evaluator with 4 replicas.

| | XMimic (JAX) | Warp, sequential | Warp, overlapped |
|---|---|---|---|
| training time | 13.85 min | 12.92 min (-6.7%) | 12.42 min (-10.3%) |
| it/s, whole run / first 1,000 iterations | 4.21 / 4.65 | 4.51 / 5.04 | 4.70 / 5.15 |
| final evaluation return | 0.861 | 0.863 | 0.860 |
| first checkpoint with return >= 0.82 | 5.29 min | 4.50 min | 4.37 min |
| held x3 (>= 0.82, no failed clip, three checkpoints) | 6.06 min | 7.97 min | 10.26 min |

The held x3 time of one run depends on sporadic single-clip failures in one of the four replicas (XMimic's README
reports up to about a minute of spread on an H100); comparing it needs several seeds per side. Learning per iteration
matches: the evaluation returns of the three runs agree checkpoint by checkpoint.

Milliseconds per phase (`tools/profile_warp.py`, `tools/profile_jax.py` with a donated carry):

| phase | Warp | XMimic |
|---|---|---|
| one collection step (physics: 14.6 ms) | 17.0 | 19.4 |
| world model, 5 updates | 48.1 | 58.5 |
| policy update (32 imagined steps) | 96.5 | 108.4 |
| critic fit | 19.4 | about 20 |
| iteration (2.5 collection steps + learning) | 206.7 | 216.6 (one XLA program) |

`runs/`: `jax_full`, `warp_seq`, `warp_ovl` (the table), `jax_seed1` and `jax_fp32` (shorter XMimic runs: a second
seed, and float32 matmuls, which learn the same per iteration at 3.2 it/s), `compare.json` (`tools/compare_runs.py`),
`run_final.sh`, the evaluator logs and the profiles.

## Checks

Each check compares against XMimic's own JAX code (the `tools/ref_*.py` scripts write the reference values):

- `tests/check_mdp.py`: task kernels and their gradients (observations, goals, rewards with the contact term,
  terminations, critic features, the world model's inputs, targets, integration and loss): relative errors near 1e-6.
- `tests/check_nn.py`, `tests/check_optim.py`: bf16 MLPs (LayerNorm+SiLU, ELU), deferred weight gradients, MuonAdam
  over several steps, running normalizers.
- `tests/check_learner.py`: the imagined policy loss and its gradients through 32 steps, the world-model loss and
  gradients, five consecutive policy updates, the critic's inputs, values and GAE targets. Warp's error against XMimic
  in float32 is the same size as XMimic's own bf16 error.
- `tests/check_physics.py`: MuJoCo Warp called directly (eager and as a CUDA graph) against XMimic's MJX steps.
- `tests/check_windows.py`, `tests/check_starts.py`, `tests/check_bins.py`: world-model windows and mirroring, policy
  starts and histories, episode statistics and the reset distribution.
- `tests/check_graph_replay.py`: scans, partitions and sorts inside the captured graphs.
- `tests/check_warmup.py`: collection statistics after the warm-up, within XMimic's seed-to-seed spread.
- `tests/check_midtrain.py`: on XMimic's own state after 200 training iterations (buffer, networks, normalizers,
  optimizer states): learner statistics, one and ten world-model updates, and 40 learner-only iterations.

The last check found the one real bug: a Warp function drew `wp.randf(state)` from a copy of the caller's random
state, so the caller's next draw repeated the number. The replay-buffer samplers tied the time index to the world
index, every update drew from the same 0.2% of the buffer, and learning was about 1.7 times slower per iteration,
while every single-step check passed.
