"""Check MuonAdam (three steps with global-norm clipping) and the running normalizer against XMimic
(data/ref_optim.npz from tools/ref_optim.py)."""

import os
import sys

import numpy as np

import warp as wp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
wp.config.quiet = True
from warpmimic import nn  # noqa: E402


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def main():
    r = dict(np.load(os.path.join(ROOT, "data", "ref_optim.npz")))
    wp.init()
    dev = "cuda:0"
    P = nn.Params(dev)
    mlp = nn.MLP(P, "net", [136, 256, 256, 256, 72], "silu", layer_norm=True, rng=np.random.default_rng(0))
    init = {k[len("init_") :]: v for k, v in r.items() if k.startswith("init_")}
    P.finalize(init)
    mlp.bind()
    lr = wp.array([4e-4], dtype=float, device=dev)
    opt = nn.MuonAdam(P, (0.9, 0.999), lr, 0, max_norm=1.0)
    for k in range(3):
        host = np.zeros(P.size, np.float32)
        for name, shape, off, _ in P.entries:
            host[off : off + int(np.prod(shape))] = r[f"g{k}_{name}"].ravel()
        wp.copy(P.grad, wp.array(host, dtype=float, device=dev))
        opt.step()
        cur = P.numpy()
        errs = {}
        for name, shape, off, _ in P.entries:
            ref, ini = r[f"p{k}_{name}"], (r[f"p{k - 1}_{name}"] if k else init[name])
            errs[name] = rel(cur[name] - ini, ref - ini)  # error of the update, not of the parameters
        print(f"step {k}: update rel err max {max(errs.values()):.2e} ({max(errs, key=errs.get)}), "
              + ", ".join(f"{n} {e:.1e}" for n, e in errs.items() if n.endswith(".w")))  # fmt: skip
    rn = nn.RunningNorm(37, dev)
    for k in range(3):
        rn.update(wp.array(r[f"rn_x{k}"], dtype=float, device=dev))
        print(f"running norm after batch {k}: rel err {rel(rn.state.numpy(), r[f'rn_{k}']):.2e}")


if __name__ == "__main__":
    main()
