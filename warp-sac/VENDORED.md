# warp-sac: original code (not a fork)

Written for this study; there is no upstream repository. Snapshot of the local repository at commit `4f994e8`.

* The algorithm follows the FastSAC recipe (FastTD3, https://arxiv.org/abs/2505.22642, and Holosoma,
  https://github.com/amazon-far/holosoma): network sizes, optimizer settings, update ratios and the replay layout are
  taken from their configurations. No code was copied; the distributional critic and observation normalization of
  FastSAC are left out (see `README.md`).
* The environment is a vectorized version of Gym `Pendulum-v1` dynamics, written from its equations.
* `baselines/torch_sac.py` and `baselines/jax_sac.py` are independent re-implementations of the same algorithm in
  PyTorch and JAX, written for the comparison.
* `public_report/` generates the public "All-Warp RL Training" page (PPO, SAC and NeRD sections). It reads results from
  the sibling projects through paths relative to the repository.

No differences from the original repository besides the snapshot itself.
