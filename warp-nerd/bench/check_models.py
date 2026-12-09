"""Parity of the Warp MLP and LSTM baselines with the PyTorch port: forward, loss, gradients, Adam steps, rollout."""

import os
import sys

import numpy as np
import torch
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from baselines.torch_nerd import Trainer, build, export_weights, make_data  # noqa: E402
from wnerd.common import rel_err  # noqa: E402
from wnerd.config import nerd_config  # noqa: E402

wp.config.quiet = True
wp.init()


def warp_model(kind, cfg, w, precision):
    if kind == "mlp":
        from wnerd.mlp import WarpMLP

        return WarpMLP(cfg, w, precision=precision)
    from wnerd.lstm import WarpLSTM

    return WarpLSTM(cfg, w, precision=precision)


def check(kind, robot="ant", B=6, precision="fp32"):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = nerd_config(robot)
    tm = build(kind, cfg)
    w = export_weights(tm)
    x, y = make_data(kind, cfg, B, "cuda", train=True)
    wm = warp_model(kind, cfg, w, precision)
    wm.tf32 = False
    wm.alloc(B, train=True)
    xw = wp.from_torch(x.reshape(-1, cfg.d_in).contiguous())
    yw = wp.from_torch(y.reshape(-1, cfg.d_out).contiguous())
    wm.forward(xw)
    out_w = wm.out_numpy() if hasattr(wm, "out_numpy") else wm.out.numpy()[:, : cfg.d_out]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
        pred_t = tm(x).float()
    out_t = pred_t.detach().reshape(-1, cfg.d_out).cpu().numpy()
    print(f"[{kind} {robot} {precision}] forward rel err {rel_err(out_w, out_t):.2e}")
    wm.backward(yw)
    loss_t = torch.nn.functional.mse_loss(pred_t, y)
    loss_t.backward()
    print(f"  loss warp {wm.loss.numpy()[0]:.6f} torch {loss_t.item():.6f}")
    gw = wm.export(wm.ps.grad_numpy)
    worst = max((rel_err(gw[n], p.grad.cpu().numpy()), n) for n, p in tm.named_parameters())
    print(f"  worst grad rel err {worst[0]:.2e} ({worst[1]})")
    tm.zero_grad()
    tr = Trainer(tm, fused=True)
    for _ in range(3):
        tr.step(x, y)
        wm.train_step(xw, yw)
    wt = export_weights(tm)
    ww = wm.export(wm.ps.numpy)
    worst = max((rel_err(ww[n], wt[n]), n) for n in ww)
    print(f"  after 3 Adam steps worst param rel err {worst[0]:.2e} ({worst[1]})")
    # rollout steps
    xi, _ = make_data(kind, cfg, B, "cuda", train=False)
    wi = warp_model(kind, cfg, wt, precision)
    wi.tf32 = False
    wi.alloc(B, train=False)
    if kind == "mlp":
        with torch.no_grad():
            pt = tm.predict(xi).cpu().numpy()
        pw = wi.predict(wp.from_torch(xi.contiguous())).numpy()
        print(f"  predict rel err {rel_err(pw, pt):.2e}")
    else:
        h = torch.zeros(cfg.lstm_layers, B, cfg.lstm_hidden, device="cuda")
        c = torch.zeros_like(h)
        for s in range(4):  # carried state over several steps
            xs = xi[:, s].contiguous()
            with torch.no_grad():
                pt = tm.step(xs, h, c).cpu().numpy()
            pw = wi.predict(wp.from_torch(xs)).numpy()
        print(f"  4-step rollout rel err {rel_err(pw, pt):.2e}, h {rel_err(wi.state_numpy()[0], h.cpu().numpy()):.2e}")


if __name__ == "__main__":
    kinds = sys.argv[1:] or ["mlp", "lstm"]
    for k in kinds:
        check(k, "ant", 6, "fp32")
        check(k, "cartpole", 5, "fp32")
        check(k, "ant", 6, "bf16")
