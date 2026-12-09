# warp-sac

Soft Actor-Critic for massively parallel environments, written entirely in [NVIDIA Warp](https://github.com/NVIDIA/warp)
with the cuBLASLt GEMM of `../warp-nn` (`warp_nn.linalg.gemm`; the measurements used `wp.gemm` of the Warp branch
`eric/warp-tensor`, see `../warp`, which makes the same cuBLASLt calls). Every training iteration (policy step
for all environments, environment step and replay-buffer write, critic, actor and temperature updates) is one CUDA
graph replay. Matching PyTorch and JAX implementations live in `baselines/` for comparison.

## Algorithm

A minimal version of FastSAC (Seo et al., [FastTD3](https://arxiv.org/abs/2505.22642) and
[Holosoma](https://github.com/amazon-far/holosoma)):

- twin Q-networks (768-384-192) evaluated as one ensemble (batched GEMMs), actor 512-256-128; every hidden layer
  is `Linear -> LayerNorm -> SiLU`; standard clipped double-Q targets (no distributional critic),
- tanh-squashed Gaussian policy, log-std squashed into [-5, 0], automatic entropy tuning (target `-|A|`),
- AdamW (lr 3e-4, betas (0.9, 0.95), weight decay 1e-3), Polyak tau 0.1 after every critic update,
- per-environment ring buffers `(N, 1024, dim)`, batch 8192, 4 critic updates and 2 actor updates per environment step.

Environment: vectorized pendulum swing-up (Gym Pendulum-v1 dynamics) with `k` pendulums per environment
(observation `3k`, action `k`), 200-step episodes. `k = 12` gives robot-like sizes (observation 36, action 12).

## Implementation (`warpsac/`)

- `nets.py`: flat parameter sets (one AdamW kernel and one Polyak kernel per network), ensemble MLPs on `linalg.gemm`
  with fused LayerNorm + SiLU forward/backward row kernels and hand-written backward passes (verified against
  PyTorch autograd by `bench/check_nets.py`), optional bf16 mixed precision (bf16 activations and GEMM operands,
  float32 master weights, gradients and LayerNorm math, via the GEMM's mixed-precision outputs).
- `sac.py`: SAC losses and their gradients as fused kernels, batch sampling, the iteration and its graph capture.
- `envs.py`: environment step fused with the replay-buffer write.

## Usage

```bash
export PYTHONPATH=.
PY=../mujoco_playground/.venv/bin/python   # warp-lang, ../warp-nn[cublas] and PyTorch installed
$PY train.py --envs 1024 --batch 8192 --precision tf32      # or bf16 / fp32
$PY baselines/torch_sac.py --mode compile+graph --precision tf32
../env/jax-rl/bin/python baselines/jax_sac.py --precision tf32
$PY bench/compare.py results/compare_tf32.json "" tf32      # all frameworks and configurations
```

## Results

`results/compare_*.json` (steady-state ms per iteration, RTX PRO 6000 Blackwell MIG 1g.24gb slice): across the three
configurations and both TF32 and bf16, Warp is 1.3-2.3x faster than `torch.compile` + a CUDA graph of the whole
iteration and 1.1-1.7x faster than a jitted JAX iteration; all three reach the same returns at the same iterations.
