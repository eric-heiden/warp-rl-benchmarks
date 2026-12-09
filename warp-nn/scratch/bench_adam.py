import os, time, numpy as np, torch, warp as wp
wp.config.quiet = True
from warp_nn.optimizers.adam import Adam
import warp_nn.optimizers._multi_tensor as mt
shapes = [(512, 48), (512,), (256, 512), (256,), (128, 256), (128,), (12, 128), (12,)]
rng = np.random.default_rng(0)
def time_graph(fn, reps=20):
    wp.synchronize()
    with wp.ScopedCapture() as c:
        for _ in range(reps): fn()
    for _ in range(3): wp.capture_launch(c.graph)
    wp.synchronize(); t0 = time.perf_counter()
    for _ in range(50): wp.capture_launch(c.graph)
    wp.synchronize(); return (time.perf_counter() - t0) / 50 / reps * 1e6
for max_norm in (None, 1.0):
    res = {}
    for fused in ("1", "0"):
        os.environ["WARP_NN_FUSED_OPTIMIZER"] = fused
        ps = [wp.array(rng.normal(size=s).astype(np.float32), device="cuda:0", requires_grad=True) for s in shapes]
        for p in ps: p.grad.fill_(0.01)
        opt = Adam(ps, lr=1e-3, max_norm=max_norm, disable_graph=True)
        res["warp-nn fused" if fused == "1" else "warp-nn per-tensor"] = time_graph(opt.step)
    tps = [torch.randn(s, device="cuda", requires_grad=True) for s in shapes]
    for p in tps: p.grad = torch.full_like(p, 0.01)
    topt = torch.optim.Adam(tps, lr=torch.tensor(1e-3, device="cuda"), fused=True, capturable=True)
    def tstep():
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(tps, max_norm, foreach=True)
        topt.step()
    for _ in range(3): tstep()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): tstep()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for _ in range(20): tstep()
    for _ in range(3): g.replay()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(50): g.replay()
    torch.cuda.synchronize(); res["torch fused Adam"] = (time.perf_counter() - t0) / 50 / 20 * 1e6
    print(f"Adam step, MLP 48-512-256-128-12 ({sum(int(np.prod(s)) for s in shapes)} params), max_norm={max_norm}: " + ", ".join(f"{k} {v:.1f} us" for k, v in res.items()))
