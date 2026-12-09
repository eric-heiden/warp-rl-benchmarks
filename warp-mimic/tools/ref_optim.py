"""Reference optimizer steps (XMimic fast_nets.optim_step with global-norm clipping, as in its world-model and policy
updates) and running-normalizer updates, for tests/check_optim.py.

    JAX_PLATFORMS=cpu taskset -c 3 .venv-jax/bin/python tools/ref_optim.py data/ref_optim.npz
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "xmimic"))

from xmimic import fast_nets as fn  # noqa: E402
from xmimic import nets, optim  # noqa: E402


def main(out):
    rng = np.random.default_rng(3)
    res = {}
    # a small world-model-shaped network: LayerNorm MLP, Muon on the hidden weights
    wm, _ = nets.wm_init(jax.random.PRNGKey(1), 136, 72, (256, 256, 256))
    wm["net"][-1]["w"] = jnp.asarray(rng.normal(0, 0.02, wm["net"][-1]["w"].shape).astype(np.float32))
    mask = {"net": nets.muon_mask(wm["net"])}
    st = optim.init(wm, mask)
    p = wm
    for k in range(3):
        g = jax.tree.map(lambda x: jnp.asarray(rng.normal(0, 0.05, x.shape).astype(np.float32)), p)
        for i, layer in enumerate(g["net"]):
            for key, v in layer.items():
                res[f"g{k}_net.{i}.{key}"] = np.asarray(v)
        g, _ = optim.clip_by_global_norm(g, 1.0)
        p, st = fn.optim_step(p, g, st, mask, jnp.float32(4e-4), betas=(0.9, 0.999))
        for i, layer in enumerate(p["net"]):
            for key, v in layer.items():
                res[f"p{k}_net.{i}.{key}"] = np.asarray(v)
    for i, layer in enumerate(wm["net"]):
        for key, v in layer.items():
            res[f"init_net.{i}.{key}"] = np.asarray(v)
    # running normalizer: three batches
    rn = nets.rn_init(37)
    for k in range(3):
        x = rng.normal(0.5 * k, 1.0 + k, (512, 37)).astype(np.float32)
        res[f"rn_x{k}"] = x
        rn = nets.rn_update(rn, jnp.asarray(x))
        res[f"rn_{k}"] = np.concatenate([np.asarray(rn["mean"]), np.asarray(rn["var"]), [float(rn["count"])]]).astype(np.float32)
    np.savez(out, **res)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
