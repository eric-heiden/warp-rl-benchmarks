"""Warp counterparts of the tensor_bench RL MLP workloads (fp32 strict), using the cuBLASLt MLP of wpg.nn."""
import json, sys, time, numpy as np, warp as wp
wp.config.quiet = True
from wpg.nn import MLP, ParamSet

@wp.kernel
def k_mse_grad(out: wp.array2d[float], y: wp.array2d[float], scale: float, d: wp.array2d[float]):
    i, j = wp.tid()
    d[i, j] = scale * (out[i, j] - y[i, j])

@wp.kernel
def k_adam(p: wp.array[float], g: wp.array[float], m: wp.array[float], v: wp.array[float], t: wp.array[float], lr: float):
    i = wp.tid()
    if i == 0:
        pass
    step = t[0] + 1.0
    mi = 0.9 * m[i] + 0.1 * g[i]
    vi = 0.999 * v[i] + 0.001 * g[i] * g[i]
    m[i] = mi
    v[i] = vi
    p[i] = p[i] - lr * (mi / (1.0 - wp.pow(0.9, step))) / (wp.sqrt(vi / (1.0 - wp.pow(0.999, step))) + 1e-8)

@wp.kernel
def k_inc(t: wp.array[float]):
    t[0] = t[0] + 1.0

def timed(fn, reps=20, rounds=20):
    fn(); wp.synchronize()
    with wp.ScopedCapture() as c:
        for _ in range(reps):
            fn()
    wp.capture_launch(c.graph); wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(rounds):
        wp.capture_launch(c.graph)
    wp.synchronize()
    return (time.perf_counter() - t0) / rounds / reps * 1e6

res = {}
rng = np.random.default_rng(0)
for name, B, sizes, train in [("rl_policy_fwd", 4096, [64, 512, 256, 128, 24], False), ("rl_policy_small", 1024, [48, 128, 128, 12], False),
                              ("rl_policy_train", 4096, [64, 512, 256, 128, 24], True)]:
    ps = ParamSet("cuda:0")
    net = MLP(ps, sizes, rng, tf32=False)
    ps.finalize()
    buf = net.buffers(B, "cuda:0")
    x = wp.array(rng.standard_normal((B, sizes[0])).astype(np.float32))
    y = wp.array(rng.standard_normal((B, sizes[-1])).astype(np.float32))
    d = wp.zeros((B, sizes[-1]), dtype=float)
    t = wp.zeros(1, dtype=float)
    if not train:
        res[name] = timed(lambda: net.forward(x, buf))
    else:
        def step():
            out = net.forward(x, buf)
            wp.launch(k_mse_grad, (B, sizes[-1]), [out, y, 2.0 / (B * sizes[-1])], outputs=[d])
            ps.g.zero_()
            net.backward(x, buf, d)
            wp.launch(k_adam, ps.p.size, [ps.p, ps.g, ps.m, ps.v, t, 1e-3])
            wp.launch(k_inc, 1, [t])
        res[name] = timed(step)
    print(f"{name}: {res[name]:.1f} us", flush=True)
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "warp_rl_mlp.json", "w"))
