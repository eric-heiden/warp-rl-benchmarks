import sys, time, numpy as np, warp as wp
wp.config.quiet = True
import warp_nn.nn as nn
import warp_nn.modules.activations._fused_softmax as fs
import warp_nn.modules.layers._fused_norm as fn
def tg(fn_, reps=20):
    fn_(); wp.synchronize()
    with wp.ScopedCapture() as c:
        for _ in range(reps): fn_()
    for _ in range(3): wp.capture_launch(c.graph)
    wp.synchronize(); t0 = time.perf_counter()
    for _ in range(30): wp.capture_launch(c.graph)
    wp.synchronize(); return (time.perf_counter() - t0) / 30 / reps * 1e6
orig_s, orig_n = fs._block_dim, fn._block_dim
for label, bs, bn in [("final", orig_s, orig_n)]:
    fs._block_dim, fn._block_dim = bs, bn
    fs._kernels.clear(); fn._kernels.clear()
    out = []
    for B in (4096, 32768):
        x = wp.array(np.random.rand(B, 256).astype(np.float32), requires_grad=True)
        sm, ln = nn.Softmax(), nn.LayerNorm(256)
        def bwd(m):
            tape = wp.Tape()
            with tape:
                y = m(x)
            g = wp.ones_like(y)
            return lambda: tape.backward(grads={y: g})
        out.append(f"B={B}: softmax fwd {tg(lambda: sm(x)):.1f} bwd {tg(bwd(sm)):.1f} | layernorm fwd {tg(lambda: ln(x)):.1f} bwd {tg(bwd(ln)):.1f}")
    print(label, "|", " || ".join(out), flush=True)
