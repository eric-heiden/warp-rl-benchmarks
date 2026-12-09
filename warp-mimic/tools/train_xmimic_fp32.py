"""XMimic's 1-GPU trainer with float32 matmuls (an ablation: does bf16 rounding change the learning curve?).

    .venv-jax/bin/python tools/train_xmimic_fp32.py --iterations 700 --log_dir runs/jax_fp32
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XM = os.path.join(ROOT, "third_party", "xmimic")
sys.path.insert(0, XM)
args = [a if not a.startswith("runs/") else os.path.join(ROOT, a) for a in sys.argv[1:]]
os.chdir(XM)
import train  # noqa: E402

train.runtime_defaults()
import jax.numpy as jnp  # noqa: E402

from xmimic import fast, fast_nets, nets  # noqa: E402

fast_nets.BF16 = jnp.float32
fast.BF16 = jnp.float32
_init = fast.FastXMimic.__init__


def _init_fp32(self, *a, **k):
    _init(self, *a, **k)
    nets.MM_OUT = jnp.float32
    nets.BF16 = jnp.float32


fast.FastXMimic.__init__ = _init_fp32
_mm = fast_nets.mm
fast_nets.mm = lambda xb, wb: jnp.dot(xb, wb, preferred_element_type=jnp.float32)
train.main(args)
