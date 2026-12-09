"""FlashNeRD parity: torch streaming == torch window forward, Warp streaming == torch streaming (fp32, fp16)."""

import os
import sys

import numpy as np
import torch
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from baselines.torch_flashnerd import build, export_weights  # noqa: E402
from wnerd.common import rel_err  # noqa: E402
from wnerd.config import FLASH  # noqa: E402
from wnerd.flash import WarpFlashNeRD  # noqa: E402

wp.config.quiet = True
wp.init()
torch.backends.cuda.matmul.allow_tf32 = False


def check(robot, B=7, T=12):
    cfg = FLASH[robot]
    m = build(cfg, random_direct=True).eval()
    w = export_weights(m)
    x = torch.randn(B, T, cfg.d_in, device="cuda") * 1.3 + 0.2
    with torch.no_grad():
        win = m(x) * m.out_std + m.out_mean  # (B, T, d_out)
        caches, step, age = m.make_state(B)
        st = torch.stack([m.step(x[:, t].contiguous(), caches, step, age) for t in range(T)], 1)
    print(f"[{robot}] torch streaming vs window rel err {rel_err(st.cpu().numpy(), win.cpu().numpy()):.2e}")
    for prec, tdt in (("fp32", None), ("fp16", torch.float16)):
        wm = WarpFlashNeRD(cfg, w, precision=prec)
        wm.tf32 = False
        wm.alloc(B)
        with torch.no_grad(), torch.autocast("cuda", dtype=tdt or torch.float32, enabled=tdt is not None):
            caches, step, age = m.make_state(B, dtype=tdt or torch.float32)
            errs = []
            for t in range(T):
                if t == 6:  # asynchronous reset of some environments
                    age[::3] = 0
                    wm.age.assign(age.int().cpu().numpy())
                xt = x[:, t].contiguous()
                pt = m.step(xt, caches, step, age).float()
                pw = wm.step(wp.from_torch(xt)).numpy()
                errs.append(rel_err(pw, pt.cpu().numpy()))
        print(f"  warp {prec} vs torch streaming (with resets): max rel err over {T} steps {max(errs):.2e}")


if __name__ == "__main__":
    check("cartpole")
    check("g1", B=5)
