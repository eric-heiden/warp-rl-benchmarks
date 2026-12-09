import time, numpy as np, warp as wp
from warp_nn import linalg
wp.config.quiet = True
def t(fn, reps=20):
    fn(); wp.synchronize()
    with wp.ScopedCapture() as c:
        for _ in range(reps): fn()
    wp.capture_launch(c.graph); wp.synchronize(); t0 = time.perf_counter()
    for _ in range(10): wp.capture_launch(c.graph)
    wp.synchronize(); return (time.perf_counter() - t0) / 10 / reps * 1e6
B = 8192
r = lambda *s: wp.array(np.random.rand(*s).astype(np.float32))
for name, a, b, out, kw in [
    ("critic L0 fwd  X(2,B,4)@W(2,4,768)", r(2, B, 4), r(2, 4, 768), r(2, B, 768), {}),
    ("critic L0 dW   X^T(2,4,B)@dZ(2,B,768)", r(2, B, 4), r(2, B, 768), r(2, 4, 768), {"trans_a": True}),
    ("critic L0 dX   dZ(2,B,768)@W^T(2,768,4)", r(2, B, 768), r(2, 4, 768), r(2, B, 4), {"trans_b": True}),
    ("actor  L0 fwd  X(1,B,3)@W(1,3,512)", r(1, B, 3), r(1, 3, 512), r(1, B, 512), {}),
    ("actor  L0 dW   X^T(1,3,B)@dZ(1,B,512)", r(1, B, 3), r(1, B, 512), r(1, 3, 512), {"trans_a": True}),
    ("critic L1 fwd  H(2,B,768)@W(2,768,384)", r(2, B, 768), r(2, 768, 384), r(2, B, 384), {}),
    ("critic L1 dW   H^T@dZ (2,768,384)", r(2, B, 768), r(2, B, 384), r(2, 768, 384), {"trans_a": True}),
    ("critic L1 dX   dZ@W^T (2,B,768)", r(2, B, 384), r(2, 768, 384), r(2, B, 768), {"trans_b": True}),
    ("critic L3 dW   H^T(2,192,B)@dZ(2,B,1)", r(2, B, 192), r(2, B, 1), r(2, 192, 1), {"trans_a": True}),
    ("actor  L3 fwd  H(1,B,128)@W(1,128,2)", r(1, B, 128), r(1, 128, 2), r(1, B, 2), {}),
]:
    print(f"{name:42s} {t(lambda: linalg.gemm(a, b, out, tf32=True, **kw)):8.1f} us")
