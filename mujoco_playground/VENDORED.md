# Vendored: MuJoCo Playground

| | |
|---|---|
| Upstream | https://github.com/google-deepmind/mujoco_playground (Apache-2.0) |
| Commit | `66640404324ddfefd0223359a7b15974c22d6d63` (main, 2026-11-09, "Reorder Getting Started ahead of Local Installation in MuJoCo Playground README.") |
| Package version | `playground` 1.0.1, with the bundled `third_party/reaf_sim` (`reaf-sim` 1.0.1) installed editable |

## Changes compared to upstream

**None.** This directory is a byte-identical snapshot of the tracked files at the commit above (`git archive`). Not
included: `.git`, the virtual environment, and the MuJoCo Menagerie assets that the playground downloads into
`.local/` on first use.

No installed dependency was modified either: the files of `mujoco-warp`, `rsl-rl-lib`, `reaf-sim`, `playground`,
`mujoco`, `warp-lang` and `torch` in the environment match their install records (checked by hash).

## How it was used

1. **PyTorch PPO baselines** for the PPO comparison in the report, with the playground's own trainer (RSL-RL 5.4.2,
   reaf-sim environments on MuJoCo Warp 4.0.0):

   ```bash
   cd mujoco_playground
   uv run --extra rl python -m mujoco_playground.rl.rsl_rl.train --env CartpoleBalance --logdir <dir>            # 200 iterations (default)
   uv run --extra rl python -m mujoco_playground.rl.rsl_rl.train --env CartpoleBalance --torch_compile_mode default --overrides '{"max_iterations": 60}' --logdir <dir>
   uv run --extra rl python -m mujoco_playground.rl.rsl_rl.train --env SO101PickCube --overrides '{"max_iterations": 300}' --logdir <dir>
   uv run --extra rl python -m mujoco_playground.rl.rsl_rl.train --env G1WholeBodyTracking \
       --env_overrides '{"trajectory_path": "<data>/dance1_subject2.npz"}' --overrides '{"max_iterations": 300}' --logdir <dir>
   # G1 scaling runs: --overrides '{"max_iterations": 15, "nworld": N}' for N in 1024, 2048, 4096
   ```

   Console logs were converted with `../warp-playground/bench/parse_rsl_log.py <log> <out.json>`; the JSON files are
   in `../warp-playground/results/torch_*.json`.

2. **G1 motion data** (not vendored; LAFAN1 is licensed CC BY-NC-ND 4.0): the retargeted clip
   `g1/dance1_subject2.csv` from the Hugging Face dataset `lvhaidong/LAFAN1_Retargeting_Dataset`, converted with the
   playground's tool:

   ```bash
   curl -L -o dance1_subject2.csv https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1/dance1_subject2.csv
   uv run --extra rl python -m mujoco_playground.tasks.whole_body.tracking.csv_to_npz \
       --input_csv=dance1_subject2.csv --output_npz=dance1_subject2.npz
   ```

3. **The Python environment for everything else.** Its `.venv` (Python 3.13, torch 2.11 for CUDA 13.0, MuJoCo Warp
   4.0.0 from git commit `6f2096f17641c32cd281529511dac80cda9a3116`) ran the Warp trainers and benchmarks, the PyTorch
   baselines of `warp-sac` and `warp-nerd`, and `warp-nn`. Warp itself came from the `eric/warp-tensor` branch via
   `PYTHONPATH` (see `../warp`), not from the installed `warp-lang` 1.18.0. To run the projects now, install the released
   `warp-lang` (1.20 or newer) and `../warp-nn` (`pip install -e ../warp-nn[cublas]`) into it instead. The full package list is in
   `../env/mujoco_playground_venv.txt`.

The Warp ports of the Cartpole, SO101 pick-cube and G1 tracking tasks are in `../warp-playground`; they export the
compiled MuJoCo models from this playground (`../warp-playground/bench/introspect_pick.py`, `introspect_g1.py`).
