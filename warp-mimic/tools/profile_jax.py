"""Time the phases of XMimic's 1-GPU iteration (its fast learner) as separate jitted programs, best of several runs.

    .venv-jax/bin/python tools/profile_jax.py
"""

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XM = os.path.join(ROOT, "third_party", "xmimic")
sys.path.insert(0, XM)
os.chdir(XM)
import train  # noqa: E402

train.runtime_defaults()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from xmimic.config import Config  # noqa: E402
from xmimic.fast import FastXMimic  # noqa: E402


STATE = {}


def bench(name, fn, args, reps=8):
    """fn(..., carry, key) -> carry, with the carry donated (no copy of the 4 GB replay buffer) and chained."""
    jf = jax.jit(fn, donate_argnums=(len(args) - 2,))
    a = list(args)
    a[-2] = STATE["carry"]
    out = jf(*a)
    jax.block_until_ready(out)
    best = 1e9
    for _ in range(reps):
        a[-2] = out
        t = time.perf_counter()
        out = jf(*a)
        jax.block_until_ready(out)
        best = min(best, time.perf_counter() - t)
    STATE["carry"] = out
    print(f"{name:34s} {best * 1000:8.2f} ms", flush=True)
    return best * 1000


def main():
    cfg = Config(eprobe_share=0.15)
    xm = FastXMimic(cfg)
    consts, carry = xm.init(jax.random.PRNGKey(0))
    warm = xm.make_warmup(cfg.warmup_steps)
    carry, _ = warm(consts, carry)
    jax.block_until_ready(carry)
    key = jax.random.PRNGKey(3)
    lr, pi_lr = jnp.float32(4e-4), jnp.float32(1.6e-3)
    res = {}
    STATE["carry"] = carry
    res["collect x10"] = bench("collection, 10 steps", lambda co, cr, k: xm.collect(co, cr, k, 10)[0], (consts, None, key))
    res["wm"] = bench("world model, 5 updates", lambda cr, k: xm.wm_updates(cr, k, lr)[0], (None, key))
    res["policy+critic"] = bench("policy update + critic fit", lambda co, cr, k: xm.policy_update(co, cr, k, lr, pi_lr)[0],
                                 (consts, None, key))
    res["policy"] = bench("policy update (no critic)", lambda co, cr, k: xm.policy_update(co, cr, k, lr, pi_lr, critic_out=True)[0],
                          (consts, None, key))
    chunk = xm.make_chunk(10)
    c2, _, _ = chunk(consts, STATE["carry"])
    jax.block_until_ready(c2)
    best = 1e9
    for _ in range(4):
        t = time.perf_counter()
        c2, st, _ = chunk(consts, c2)
        jax.block_until_ready(c2)
        best = min(best, time.perf_counter() - t)
    res["iteration"] = best * 100
    print(f"{'full iteration (10-iteration program)':34s} {best * 100:8.2f} ms -> {10 / best:.2f} it/s", flush=True)
    print({k: round(v, 2) for k, v in res.items()})


if __name__ == "__main__":
    main()
