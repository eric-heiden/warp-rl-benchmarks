"""After CUDA-graph replays of the collection and learner graphs, check the results of the pieces that use temporary
memory or host-side planning inside the capture: the reset CDF (array_scan), the policy-start partition (array_scan),
and the critic's minibatch permutations (radix_sort_pairs)."""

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


def main():
    cfg = Config(num_envs=1024, buffer_steps=100, pi_batch=512, wm_batch=512, warmup_steps=40, eprobe_share=0.0, log_dir=tempfile.mkdtemp(prefix="warpmimic_"))
    wp.init()
    from warpmimic.trainer import WarpMimic

    tr = WarpMimic(cfg, log=lambda *a: None)
    g = tr.capture("collect", tr.collect_step)
    for _ in range(40):
        wp.capture_launch(g)
    tr.learn()
    gr = {}
    for name, fn in (("wm", tr.learn_wm), ("pol", tr.learn_pol), ("crit", tr.critic_fit)):
        with wp.ScopedCapture() as cap:
            fn()
        gr[name] = cap.graph
    prev = None
    for it in range(6):
        for _ in range(3):
            wp.capture_launch(g)
        for n in ("wm", "pol", "crit"):
            wp.capture_launch(gr[n])
        wp.synchronize()
        probs, cdf = tr.probs.numpy(), tr.cdf.numpy()
        perms = tr.perms.numpy().reshape(cfg.critic_epochs, -1)
        n = perms.shape[1]
        ok_perm = all(np.array_equal(np.sort(p), np.arange(n)) for p in perms)
        ok = tr.cand_ok.numpy()
        scan = tr.cand_scan.numpy()
        ag, en = tr.cand_age.numpy(), tr.cand_env.numpy()
        idx = np.argsort((ok == 0).astype(np.int32), kind="stable")[: tr.B]
        sel_ok = np.array_equal(tr.sel_age.numpy(), ag[idx]) and np.array_equal(tr.sel_env.numpy(), en[idx])
        cur = (tr.sel_age.numpy().copy(), tr.ws_S.numpy()[0].copy(), tr.seed.numpy()[0], tr.HF.numpy().copy())
        if prev is not None:
            print(f"   vs previous iteration: starts identical share {np.mean(cur[0] == prev[0]):.3f}, wm windows identical "
                  f"{np.array_equal(cur[1], prev[1])}, seed {prev[2]} -> {cur[2]}")
        prev = cur
        print(f"iteration {it}: cdf err {np.abs(cdf - np.cumsum(probs, dtype=np.float64)).max() / cdf[-1]:.1e} | start scan ok "
              f"{np.array_equal(scan, np.concatenate([[0], np.cumsum(ok)[:-1]]))} | selection ok {sel_ok} | critic perms are permutations {ok_perm}"
              f" | perms differ across epochs {not np.array_equal(perms[0], perms[1])}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
