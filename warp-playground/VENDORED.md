# warp-playground: original code (not a fork)

Written for this study; there is no upstream repository. Snapshot of the local repository at commit `1c11253`.
It re-implements parts of other projects, which are not copied but ported:

| File | Ported from |
|---|---|
| `wpg/envs/cartpole.py` | `mujoco_playground/tasks/dm_control_suite/cartpole.py` (CartpoleBalance / SwingUp, reaf-sim version) |
| `wpg/envs/pick_cube.py` | `mujoco_playground/tasks/manipulation/pick_cube` with the SO101 overrides |
| `wpg/envs/g1_tracking.py` | `mujoco_playground/tasks/whole_body/tracking` (`task.py`, `motion_command.py`, `mdp.py`, `reset.py`) |
| `wpg/ppo.py` | the PPO algorithm of RSL-RL 5.4.2 (`rsl_rl.algorithms.PPO`: clipped surrogate and value losses, GAE, adaptive KL learning rate) |
| `wpg/nn.py`, `wpg/fused.py` | RSL-RL's MLP actor / critic (ELU, scalar Gaussian std), on `warp_nn.linalg.gemm` (`wp.gemm` of the Warp branch when measured) or fused tile kernels |

The playground and RSL-RL themselves are unmodified (see `../mujoco_playground/VENDORED.md`).

## Differences from the original repository

* Not included: `assets/so101_pick_cube.mjb` and `assets/g1_tracking.mjb` (68 and 71 MB), the compiled MuJoCo models
  exported from the playground. The `*_info.json` files next to them are included. Regenerate the models with:

  ```bash
  cd ../mujoco_playground
  PYTHONPATH=../warp-playground .venv/bin/python ../warp-playground/bench/introspect_pick.py
  PYTHONPATH=../warp-playground .venv/bin/python ../warp-playground/bench/introspect_g1.py <data>/dance1_subject2.npz
  ```

  Both scripts write to `warp-playground/assets` of this repository.
* `bench/pdl/` holds only the CUDA sources of the launch-overhead experiments; the compiled binaries are not included.

## Contents

* `wpg/train.py`: trainer entry point, one CUDA graph per PPO iteration (`--env CartpoleBalance|SO101PickCube|G1WholeBodyTracking`,
  `--num_envs`, `--iterations`, `--pdl`, `--reset_forward full|kinematics|none`, `--split_graphs`, `--json`). The G1 motion
  clip is read from `$G1_TRAJECTORY` (default `data/lafan1_g1/dance1_subject2.npz` of this repository; see
  `../mujoco_playground/VENDORED.md` for how to produce it)
* `bench/`: validation against the PyTorch environments (`validate_pick.py`, `validate_g1.py`), profiling (`nsys_*.py`,
  `kernel_times.py`, `step_breakdown.py`, `sim_floor.py`), launch-parameter sweeps, the tensor RL MLP benchmark
  (`tensor_rl_mlp.py`) and `parse_rsl_log.py` for the RSL-RL baseline logs
* `results/`: training logs of the Warp and PyTorch runs used in the report
* `report/index.html`: the rendered PPO report page
