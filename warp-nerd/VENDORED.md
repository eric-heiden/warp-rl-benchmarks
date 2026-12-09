# warp-nerd: original code (not a fork)

Written for this study; there is no upstream repository. Snapshot of the local repository at commit `657c357`.
It re-implements published models; no code was copied:

* **NeRD** (Neural Robot Dynamics, Xu et al., CoRL 2025; paper https://arxiv.org/abs/2508.15755, code
  https://github.com/NVlabs/neural-robot-dynamics, Apache-2.0). `baselines/torch_nerd.py` re-implements the released
  transformer (nanoGPT blocks with bias-free LayerNorm, exact GELU, `MLPDeterministic` head), MLP and LSTM baselines
  with the same module structure and geometries (`wnerd/config.py` lists them), so the PyTorch path matches the
  reference. NeRD ships no LSTM configuration; the 2 x 256 LSTM is our choice.
* **FlashNeRD** (https://arxiv.org/abs/2610.09130): its code was not public when this was written (newton-neural,
  https://github.com/newton-physics/newton-neural, has since published it; `../warp-flashnerd` runs that version in
  Warp). `baselines/torch_flashnerd.py` and
  `wnerd/flash.py` rebuild the ParallelNeRD model from the paper's equations and the geometries in the public
  Isaac Lab pull request https://github.com/isaac-sim/IsaacLab/pull/8472; the parameter counts match the paper
  (2,692,948 and 10,739,936). Details the paper leaves open (for example a lag bias per head) are our reading.
* `wnerd/` is the Warp implementation (fused attention, LayerNorm / RMSNorm, LSTM cell, hand-written backward passes,
  Adam with clipping), `baselines/jax_nerd.py` the JAX port, `bench/` the parity checks (`check_*.py`), runners
  (`warp_nerd.py`, `warp_flash.py`), the resumable sweep (`sweep.py`), the kernel profile and the report generator.
* `results/`: `sweep.jsonl` (final results), `sweep_warpsum.jsonl` and `sweep_v1.jsonl` (Warp rows before the Warp
  branch was trimmed and before the last kernel changes), `profile.json`, sweep logs, and the rendered `report.html`.

No differences from the original repository besides the snapshot itself.
