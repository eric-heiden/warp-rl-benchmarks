"""Time the LayerNorm+SiLU tile kernels for rows-per-block choices (2048 x 1024 bf16, as in the world model)."""

import os
import sys

import numpy as np

import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
wp.config.quiet = True
from warpmimic import nn  # noqa: E402


def timed(fn, reps=20):
    with wp.ScopedCapture() as cap:
        for _ in range(10):
            fn()
    best = 1e9
    for _ in range(reps):
        e0, e1 = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
        wp.record_event(e0)
        wp.capture_launch(cap.graph)
        wp.record_event(e1)
        wp.synchronize_event(e1)
        best = min(best, wp.get_event_elapsed_time(e0, e1) / 10)
    return best * 1000


def main():
    wp.init()
    M, n = 2048, 1024
    BF = wp.bfloat16
    pre = wp.array(np.random.randn(M, n).astype(np.float32), dtype=float)
    preb = wp.zeros((M, n), dtype=BF)
    wp.launch(nn._cast_bf16_2d, dim=(M, n), inputs=[pre, preb])
    g, b = wp.ones(n, dtype=float), wp.zeros(n, dtype=float)
    mu, rs, out, dh, dpre = wp.zeros(M), wp.zeros(M), wp.zeros((M, n), dtype=BF), wp.zeros((M, n), dtype=BF), wp.zeros((M, n), dtype=BF)
    gg, gb = wp.zeros(n), wp.zeros(n)
    for bd in (128, 256):
        for R in (1, 2, 4, 8, 16):
            fwd, _ = nn.ln_kernels(n, R, False)
            tf = timed(lambda: wp.launch_tiled(fwd, dim=[M // R], inputs=[preb, b, g, b, mu, rs, out], block_dim=bd))
            res = [f"fwd {tf:6.1f} us"]
            for pg in (False, True):
                _, bwd = nn.ln_kernels(n, R, pg)
                tb = timed(lambda: wp.launch_tiled(bwd, dim=[M // R], inputs=[dh, preb, b, mu, rs, g, b, dpre, gg, gb], block_dim=bd))
                res.append(f"bwd{'+grads' if pg else ''} {tb:6.1f} us")
            print(f"block {bd:3d} rows {R:2d}: " + "  ".join(res), flush=True)


if __name__ == "__main__":
    main()
