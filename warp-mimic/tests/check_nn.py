"""Check warpmimic.nn (bf16 MLP forward/backward with deferred weight gradients, LayerNorm+SiLU and ELU paths, Muon's
Newton-Schulz) against a float64 NumPy reference."""

import os
import sys

import numpy as np

import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
wp.config.quiet = True
from warpmimic import nn  # noqa: E402


def np_forward(params, x, sizes, ln):
    hs, cache = [x], []
    h = x
    n = len(sizes) - 1
    for i in range(n):
        pre = h @ params[f"m.{i}.w"] + params[f"m.{i}.b"]
        if i == n - 1:
            return pre, hs, cache
        if ln:
            mu = pre.mean(-1, keepdims=True)
            var = ((pre - mu) ** 2).mean(-1, keepdims=True)
            r = 1 / np.sqrt(var + 1e-5)
            xh = (pre - mu) * r
            y = xh * params[f"m.{i}.ln_g"] + params[f"m.{i}.ln_b"]
            s = 1 / (1 + np.exp(-y))
            h = y * s
            cache.append((xh, r, y, s))
        else:
            h = np.where(pre > 0, pre, np.exp(pre) - 1)
            cache.append(pre)
        hs.append(h)


def np_backward(params, sizes, ln, hs, cache, dout):
    n = len(sizes) - 1
    g = {}
    d = dout
    for i in range(n - 1, -1, -1):
        g[f"m.{i}.w"] = hs[i].T @ d
        g[f"m.{i}.b"] = d.sum(0)
        dh = d @ params[f"m.{i}.w"].T
        if i == 0:
            return g, dh
        if ln:
            xh, r, y, s = cache[i - 1]
            dy = dh * s * (1 + y * (1 - s))
            g[f"m.{i - 1}.ln_g"] = (dy * xh).sum(0)
            g[f"m.{i - 1}.ln_b"] = dy.sum(0)
            dxh = dy * params[f"m.{i - 1}.ln_g"]
            d = r * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True))
        else:
            pre = cache[i - 1]
            d = dh * np.where(pre > 0, 1.0, np.exp(pre))


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def check_mlp(ln, sizes, B=512, steps=3, mode="defer"):
    dev = "cuda:0"
    rng = np.random.default_rng(1)
    P = nn.Params(dev)
    mlp = nn.MLP(P, "m", sizes, "silu" if ln else "elu", layer_norm=ln, rng=rng)
    init = dict(mlp.init)
    for k in init:
        if "ln_" in k:
            init[k] = init[k] + rng.normal(0, 0.1, init[k].shape).astype(np.float32)
    P.finalize(init)
    mlp.bind()
    run = nn.MLPRun(mlp, B * steps, steps=steps, param_grads=mode)
    sizes = mlp.sizes
    x = np.zeros((steps, B, sizes[0]), np.float32)
    x[..., : mlp.real[0]] = rng.normal(0, 1, (steps, B, mlp.real[0]))
    R = np.zeros((steps, B, sizes[-1]), np.float32)
    R[..., : mlp.real[-1]] = rng.normal(0, 1, (steps, B, mlp.real[-1]))
    X = [wp.array(x[t], dtype=float, device=dev, requires_grad=True) for t in range(steps)]
    O = [wp.zeros((B, sizes[-1]), dtype=float, device=dev, requires_grad=True) for t in range(steps)]
    tape = wp.Tape()
    P.grad.zero_()
    with tape:
        if mode == "defer":
            run.record_param_grads(tape)
        for t in range(steps):
            run.forward(X[t], O[t], t=t, tape=tape)
    tape.backward(grads={O[t]: wp.array(R[t], dtype=float, device=dev) for t in range(steps)})
    params = {k: v.astype(np.float64) for k, v in P.numpy().items()}
    out_err, dx_err = [], []
    gsum = None
    for t in range(steps):
        out, hs, cache = np_forward(params, x[t].astype(np.float64), sizes, ln)
        g, dx = np_backward(params, sizes, ln, hs, cache, R[t].astype(np.float64))
        out_err.append(rel(O[t].numpy(), out))
        dx_err.append(rel(X[t].grad.numpy(), dx))
        gsum = g if gsum is None else {k: gsum[k] + g[k] for k in g}
    gw = P.numpy(P.grad)
    perr = {k: rel(gw[k], gsum[k]) for k in gsum}
    print(f"{'LN+SiLU' if ln else 'ELU'} {mode}: out {max(out_err):.2e}  dx {max(dx_err):.2e}  "
          f"params max {max(perr.values()):.2e} ({max(perr, key=perr.get)})")


def check_ns():
    dev = "cuda:0"
    rng = np.random.default_rng(2)
    for shape in ((256, 128), (128, 128)):
        P = nn.Params(dev)
        P.add("a.w", shape, muon=True)
        P.add("b.w", shape, muon=True)
        G = {"a.w": rng.normal(0, 1, shape).astype(np.float32), "b.w": rng.normal(0, 1, shape).astype(np.float32)}
        P.finalize({"a.w": np.zeros(shape), "b.w": np.zeros(shape)})
        lr = wp.array([1.0], dtype=float, device=dev)
        opt = nn.MuonAdam(P, (0.9, 0.95), lr, 0, max_norm=1e9)
        gv = P.view(P.grad, 0)
        wp.copy(gv, wp.array(G["a.w"], dtype=float, device=dev))
        wp.copy(P.view(P.grad, 1), wp.array(G["b.w"], dtype=float, device=dev))
        opt.step()
        out = P.numpy()
        for k in ("a.w", "b.w"):
            g = G[k].astype(np.float64)
            # reference: Nesterov input g + m (buf - g) with buf = (1 - m) g, then 5 quintic NS steps in float64
            X = g + 0.95 * ((1 - 0.95) * g - g)
            tall = X.shape[0] > X.shape[1]
            if tall:
                X = X.T
            X = X / max(np.linalg.norm(X), 1e-7)
            a, b, c = nn.NS
            for _ in range(5):
                A = X @ X.T
                X = a * X + (b * A + c * A @ A) @ X
            if tall:
                X = X.T
            ref = -0.2 * np.sqrt(max(shape)) * X
            print(f"Muon {shape} {k}: rel {rel(out[k], ref):.2e}")


if __name__ == "__main__":
    wp.init()
    check_mlp(True, [133, 256, 256, 70])
    check_mlp(False, [200, 256, 128, 29])
    check_mlp(False, [200, 256, 128, 29], steps=1, mode="now")
    check_ns()
