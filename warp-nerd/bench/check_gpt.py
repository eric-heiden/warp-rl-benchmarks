"""Parity of the Warp NeRD transformer with the PyTorch port: forward, loss, gradients, Adam steps, rollout step."""

import os
import sys

import numpy as np
import torch
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from baselines.torch_nerd import Trainer, build, export_weights, make_data  # noqa: E402
from wnerd.common import rel_err  # noqa: E402
from wnerd.config import nerd_config  # noqa: E402
from wnerd.gpt import WarpGPT  # noqa: E402

wp.config.quiet = True


def check(robot="ant", B=6, precision="fp32"):
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = nerd_config(robot)
    tm = build("gpt", cfg)
    w = export_weights(tm)
    x, y = make_data("gpt", cfg, B, "cuda")
    wm = WarpGPT(cfg, w, precision=precision)
    wm.tf32 = False
    wm.alloc(B, train=True)
    xw = wp.from_torch(x.reshape(-1, cfg.d_in).contiguous())
    yw = wp.from_torch(y.reshape(-1, cfg.d_out).contiguous())
    wm.forward(xw)
    out_w = wm.out.numpy()[:, : cfg.d_out]
    out_t = tm(x).detach().reshape(-1, cfg.d_out).cpu().numpy()
    print(f"[{robot} {precision}] forward rel err {rel_err(out_w, out_t):.2e}")
    wm.backward(yw)
    loss_t = torch.nn.functional.mse_loss(tm(x), y)
    loss_t.backward()
    print(f"  loss warp {wm.loss.numpy()[0]:.6f} torch {loss_t.item():.6f}")
    gw = wm.export_grads()
    worst = max(((rel_err(gw[n], p.grad.cpu().numpy()), n) for n, p in tm.named_parameters()))
    print(f"  worst grad rel err {worst[0]:.2e} ({worst[1]})")
    # Adam steps (with clipping)
    tm.zero_grad()
    tr = Trainer(tm, fused=True)
    for _ in range(3):
        tr.step(x, y)
        wm.train_step(xw, yw)
    wt = export_weights(tm)
    ww = wm.export_weights()
    worst = max((rel_err(ww[n], wt[n]), n) for n in ww)
    print(f"  after 3 Adam steps worst param rel err {worst[0]:.2e} ({worst[1]})")
    # rollout step, full window and last-step only
    with torch.no_grad():
        pt = tm.predict(x).cpu().numpy()
        pt_last = tm.predict(x, last_only=True).cpu().numpy()
    print(f"  torch last_only vs full: {rel_err(pt_last, pt):.2e}")
    for last in (False, True):
        wi = WarpGPT(cfg, wt, precision=precision)
        wi.tf32 = False
        wi.alloc(B, train=False, last_only=last)
        pw = wi.predict(xw).numpy()
        print(f"  predict last_only={last} rel err {rel_err(pw, pt):.2e}")


if __name__ == "__main__":
    check("ant", 6, "fp32")
    check("cartpole", 5, "fp32")
    check("ant", 6, "bf16")
