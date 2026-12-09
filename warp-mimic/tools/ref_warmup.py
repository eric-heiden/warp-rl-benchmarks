"""XMimic's normalizer states and episode statistics after its 64 warm-up collection steps (initial policy), for comparing
the Warp collection statistically (tests/check_warmup.py).

    .venv-jax/bin/python tools/ref_warmup.py data/ref_warmup.npz [seed]
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XM = os.path.join(ROOT, "third_party", "xmimic")
sys.path.insert(0, XM)
OUT = os.path.abspath(sys.argv[1])
os.chdir(XM)
import train  # noqa: E402

train.runtime_defaults()
import jax  # noqa: E402
import numpy as np  # noqa: E402

from xmimic.config import Config  # noqa: E402
from xmimic.fast import FastXMimic  # noqa: E402


def main():
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    cfg = Config(eprobe_share=0.0)
    xm = FastXMimic(cfg)
    consts, carry = xm.init(jax.random.PRNGKey(seed))
    carry, st = xm.make_warmup(cfg.warmup_steps)(consts, carry)
    res = {}
    for g, key in (("pi_b", "obs_norm"), ("pi_b", "goal_norm"), ("wm_b", "in_norm"), ("wm_b", "out_norm"), ("wm_b", "inc_norm")):
        n = carry[g][key]
        res[key] = np.concatenate([np.asarray(n["mean"]), np.asarray(n["var"]), [float(n["count"])]]).astype(np.float32)
    st = jax.device_get(st)
    res["n_done"] = np.asarray(st["n_done"])
    res["ep_len_sum"] = np.asarray(st["ep_len_sum"])
    res["r"] = np.asarray(st["r"])
    res["term_sum"] = np.asarray(st["term_sum"])
    res["ep_step"] = np.asarray(carry["env"]["ep_step"])
    np.savez(OUT, **res)
    print("wrote", OUT, "n_done", res["n_done"].sum(), "mean r", res["r"].mean())


if __name__ == "__main__":
    main()
