import time, numpy as np, torch, warp as wp
from warp_nn import linalg
wp.config.quiet = True
torch.backends.cuda.matmul.allow_tf32 = False
B = 1024
# (name, M, N, K, trans_a, trans_b, beta): y = op(A) @ op(B)
cases = [("fc1 fwd  x@W1^T", B, 400, 784, False, True), ("fc4 fwd  h@W4^T", B, 784, 400, False, True),
         ("fc4 dX   G@W4", B, 400, 784, False, False), ("fc4 dW   G^T@h", 784, 400, B, True, False),
         ("fc1 dW   G^T@x", 400, 784, B, True, False), ("fc3 dW   G^T@z", 400, 20, B, True, False),
         ("fc21 dW  G^T@h", 20, 400, B, True, False), ("fc3 dX   G@W3", B, 20, 400, False, False)]
def tg(fn, reps=20):
    wp.synchronize()
    with wp.ScopedCapture() as c:
        for _ in range(reps): fn()
    for _ in range(3): wp.capture_launch(c.graph)
    wp.synchronize(); t0 = time.perf_counter()
    for _ in range(30): wp.capture_launch(c.graph)
    wp.synchronize(); return (time.perf_counter() - t0) / 30 / reps * 1e6
def tt(fn, reps=20):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps): fn()
    for _ in range(3): g.replay()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(30): g.replay()
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / 30 / reps * 1e6
for name, M, N, K, ta, tb in cases:
    A = np.random.rand(*((K, M) if ta else (M, K))).astype(np.float32); Bm = np.random.rand(*((N, K) if tb else (K, N))).astype(np.float32)
    a, b = wp.array(A), wp.array(Bm); c = wp.zeros((M, N), dtype=float)
    t0 = tg(lambda: linalg.gemm(a, b, c, trans_a=ta, trans_b=tb))
    t1 = tg(lambda: linalg.gemm(a, b, c, trans_a=ta, trans_b=tb, beta=1.0))
    ta_, tb_ = torch.tensor(A, device="cuda"), torch.tensor(Bm, device="cuda"); tc = torch.zeros(M, N, device="cuda")
    oa = ta_.t() if ta else ta_; ob = tb_.t() if tb else tb_
    t2 = tt(lambda: torch.mm(oa, ob, out=tc))
    t3 = tt(lambda: tc.addmm_(oa, ob))
    print(f"{name:18s} M={M:5d} N={N:4d} K={K:5d}: warp_nn.linalg.gemm {t0:6.1f} (beta=1 {t1:6.1f})   torch mm {t2:6.1f} (addmm_ {t3:6.1f}) us", flush=True)
