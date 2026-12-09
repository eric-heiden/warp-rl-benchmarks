# warp-mimic: original code (not a fork)

Written for this study: XMimic's world-model motion tracker (SuperMimic / BlinkMimic recipe, Unitree G1, all 40
LAFAN1 clips) reimplemented with Warp for everything, compared against XMimic's own JAX trainer. Snapshot of a local
repository at commit `a008f0e`. `README.md` has the method, setup, results and the list of checks.

| | |
|---|---|
| Baseline | XMimic, https://github.com/nico-bohlinger/xmimic (MIT), at `2616fce7b26d49153d042f962a7d80ee3ae11ab1` (2026-11-17) |
| Warp | the released `warp-lang` with `../warp-nn`'s `warp_nn.linalg.gemm`. The results were measured with the branch `eric/warp-tensor` (`../warp/patches`) on 1–21 and 24–25, when the ELU was a `wp.func` activation of `wp.gemm` (patch 24, removed again by 26); the trainer now launches the same ELU kernel itself after the GEMM and runs on any of these Warp versions (22–23 do not change Linux behavior on sm_120) |
| Python | 3.11; `../env/warp_mimic_warp_venv.txt` (MuJoCo Warp 3.17, cuBLAS 13) and `../env/warp_mimic_jax_venv.txt` (XMimic's `requirements.txt`: JAX 0.7.2 for CUDA 12, MJX with the MuJoCo Warp 3.17 backend) |

The trainer reads XMimic's motion data and model constants through `data/xmimic_g1.npz`, exported from an XMimic
clone with `tools/export_xmimic_data.py`. `warpmimic/_kin_gen.py` is generated from that file by `warpmimic/gen_kin.py`
and committed because its first compilation takes about 75 s per variant.

Not included (see `README.md`, Setup):

* `third_party/`: clones of XMimic (needed: data download, JAX baseline, evaluator, reference values for the checks),
  and of BlinkMimic, InstantTrack and SuperMimic (read only for reference).
* `data/*.npz`: the exported motion and the JAX reference values of the checks (`tools/ref_*.py` regenerate them).
* Training checkpoints (`runs/*/ckpt_*.npz`); the evaluation CSVs and logs from them are included.
