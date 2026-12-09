# warp-playground

MuJoCo Playground (google-deepmind/mujoco_playground 1.0.1, reaf-sim + RSL-RL 5.4.2 in torch) re-implemented
entirely in Warp: environments (MuJoCo Warp physics, observations, rewards, resets, domain randomization) and
PPO (MLPs on cuBLASLt via `warp_nn.linalg.gemm`, GAE, minibatching, Adam, adaptive LR) run as **one CUDA graph per
training iteration**, with no host synchronization.

Runs with the released `warp-lang` (1.20 or newer) and `../warp-nn` (`pip install -e ../warp-nn[cublas]`). The report's
measurements used the Warp branch `eric/warp-tensor` (`../warp`), whose capture arenas keep MuJoCo Warp's post-reset
`forward` inside a conditional graph node and whose `--pdl` enables programmatic dependent launch; with the released
Warp, `wpg/compat.py` runs that `forward` on every step instead (same results, one `forward` per step more) and
ignores `--pdl`.

```bash
cd ../mujoco_playground   # uses its .venv (mujoco, mujoco_warp 4.0.0; torch only for baselines/validation)
PYTHONPATH=../warp-playground .venv/bin/python -m wpg.train --env CartpoleBalance --iterations 200
PYTHONPATH=../warp-playground .venv/bin/python -m wpg.train --env SO101PickCube --iterations 300
```

* `wpg/ppo.py` – RSL-RL-equivalent PPO, all scalars on device
* `wpg/nn.py` – MLP: cuBLASLt GEMMs (TF32 like the playground), ELU kernels with fused bias gradients
* `wpg/envs/cartpole.py`, `wpg/envs/pick_cube.py` – task ports (PickCube validated against the torch env in lockstep)
* `bench/` – profiling, validation and microbenchmarks; `results/` – training logs
