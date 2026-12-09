import os, sys, numpy as np, warp as wp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
wp.config.quiet = True
import vae_losses_extract as L
rng = np.random.default_rng(0)
for B in (1, 37, 128):
    p0 = rng.uniform(0.01, 0.99, (B, 784)).astype(np.float32); t0 = rng.uniform(0, 1, (B, 784)).astype(np.float32)
    m0 = rng.normal(size=(B, 20)).astype(np.float32); lv0 = rng.normal(size=(B, 20)).astype(np.float32) * 0.5
    p = wp.array(p0, requires_grad=True); t = wp.array(t0); m = wp.array(m0, requires_grad=True); lv = wp.array(lv0, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)
    tape = wp.Tape()
    with tape:
        L.launch_losses(p, t, m, lv, loss)
    tape.backward(loss)
    ref = -(t0 * np.log(p0) + (1 - t0) * np.log(1 - p0)).sum() - 0.5 * (1 + lv0 - m0 ** 2 - np.exp(lv0)).sum()
    dp = -(t0 / p0 - (1 - t0) / (1 - p0)); dm = m0; dlv = -0.5 * (1 - np.exp(lv0))
    print(B, "loss rel err", abs(loss.numpy()[0] - ref) / abs(ref), "dp", np.abs(p.grad.numpy() - dp).max(), "dmu", np.abs(m.grad.numpy() - dm).max(), "dlogvar", np.abs(lv.grad.numpy() - dlv).max())
