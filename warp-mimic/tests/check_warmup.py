"""Compare the Warp collection with XMimic's statistically: normalizer states and episode statistics after the 64 warm-up
collection steps with the initial policy (data/ref_warmup*.npz from tools/ref_warmup.py, one per XMimic seed)."""

import glob
import os
import sys
import tempfile

import numpy as np

import warp as wp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "xmimic"))
wp.config.quiet = True
from xmimic.config import Config  # noqa: E402


def compare(a, b, D):
    """Mean difference in units of the reference std, and the log variance ratio, over the dimensions."""
    ma, va, mb, vb = a[:D], a[D : 2 * D], b[:D], b[D : 2 * D]
    dm = np.abs(ma - mb) / np.sqrt(np.maximum(vb, 1e-12))
    lv = np.abs(np.log(np.maximum(va, 1e-12) / np.maximum(vb, 1e-12)))
    return dm, lv


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cfg = Config(eprobe_share=0.0, seed=seed, log_dir=tempfile.mkdtemp(prefix="warpmimic_"))
    wp.init()
    from warpmimic.trainer import WarpMimic

    tr = WarpMimic(cfg, log=lambda *a: None)
    nd = []
    g = tr.capture("collect", tr.collect_step)
    for _ in range(cfg.warmup_steps - 1):
        wp.capture_launch(g)
    wp.synchronize()
    cst = tr.cst.numpy()
    mine = {"obs_norm": tr.obs_norm.state.numpy(), "goal_norm": tr.goal_norm.state.numpy(), "in_norm": tr.in_norm.state.numpy(),
            "out_norm": tr.out_norm.state.numpy(), "inc_norm": tr.inc_norm.state.numpy()}  # fmt: skip
    refs = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(ROOT, "data", "ref_warmup*.npz")))]
    print(f"warp: episodes ended {cst[1]:.0f}, mean length {cst[2] / max(cst[1], 1):.1f}, terminations {cst[4]:.0f}; mean ep_step now "
          f"{tr.ep_step.numpy().mean():.1f}")  # fmt: skip
    for i, r in enumerate(refs):
        print(f"xmimic {i}: episodes ended {r['n_done'].sum():.0f}, mean length {r['ep_len_sum'].sum() / max(r['n_done'].sum(), 1):.1f}, "
              f"terminations {r['term_sum'].sum():.0f}; mean ep_step now {r['ep_step'].mean():.1f}")  # fmt: skip
    for key, D in (("obs_norm", 99), ("goal_norm", 730), ("in_norm", 133), ("out_norm", 70), ("inc_norm", 70)):
        line = f"{key:10s}"
        for i, r in enumerate(refs):
            dm, lv = compare(mine[key], r[key], D)
            line += f" | warp vs xmimic{i}: mean diff/std max {dm.max():.3f} (median {np.median(dm):.3f}), |log var ratio| max {lv.max():.3f} (dim {lv.argmax()})"
        if len(refs) > 1:
            dm, lv = compare(refs[1][key], refs[0][key], D)
            line += f" || xmimic1 vs xmimic0: {dm.max():.3f} ({np.median(dm):.3f}), {lv.max():.3f} (dim {lv.argmax()})"
        print(line)


if __name__ == "__main__":
    main()
