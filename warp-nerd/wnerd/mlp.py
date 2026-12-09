"""NeRD MLP baseline in Warp: ``[512, 256, 128]`` ReLU encoder + ``[64]`` ReLU head + linear output.

Every layer is one ``warp_nn.linalg.gemm`` with a fused bias (+ ReLU) epilogue; the backward pass uses the bias-gradient
epilogue of the weight-gradient GEMMs and a ReLU-mask kernel per hidden layer. Weights are stored ``(in, out)``.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .common import ParamSet, adam_step, mm, mse_loss_grad, normalize_input, pad_to, relu_backward, unnormalize_rows
from .config import NeRDConfig


class WarpMLP:
    def __init__(self, cfg: NeRDConfig, weights: dict | None = None, precision="fp32", device="cuda:0", seed=0):
        self.cfg, self.device = cfg, device
        self.lowp = precision in ("bf16", "fp16")
        self.AT = {"bf16": wp.bfloat16, "fp16": wp.float16}.get(precision, wp.float32)
        self.tf32 = True
        self.din_p = pad_to(cfg.d_in, 8)
        self.dout_p = pad_to(cfg.d_out, 8)
        self.sizes = [self.din_p, *cfg.mlp_sizes, cfg.head_hidden, self.dout_p]
        self.names = [f"enc.{i}" for i in range(len(cfg.mlp_sizes))] + ["head.l1", "head.l2"]
        if weights is None:
            weights = self._random_weights(seed)
        ps = ParamSet(device)
        for i, n in enumerate(self.names):
            W = np.asarray(weights[n + ".weight"], np.float32).T  # (in, out)
            b = np.asarray(weights[n + ".bias"], np.float32)
            Wp = np.zeros((self.sizes[i], self.sizes[i + 1]), np.float32)
            Wp[: W.shape[0], : W.shape[1]] = W
            bp = np.zeros(self.sizes[i + 1], np.float32)
            bp[: b.shape[0]] = b
            ps.add(n + ".weight", Wp.shape, Wp)
            ps.add(n + ".bias", bp.shape, bp)
        self.ps = ps.finalize(self.AT if self.lowp else None)
        arr = lambda k: wp.array(np.asarray(weights[k], np.float32), dtype=float, device=device)  # noqa: E731
        self.in_mean, self.in_std = arr("in_mean"), arr("in_std")
        self.out_mean, self.out_std = arr("out_mean"), arr("out_std")

    def _random_weights(self, seed):
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        sizes = [cfg.d_in, *cfg.mlp_sizes, cfg.head_hidden, cfg.d_out]
        w = {}
        for i, n in enumerate(self.names):
            w[n + ".weight"] = (rng.standard_normal((sizes[i + 1], sizes[i])) / np.sqrt(sizes[i])).astype(np.float32)
            w[n + ".bias"] = np.zeros(sizes[i + 1], np.float32)
        w["in_mean"], w["in_std"] = np.zeros(cfg.d_in, np.float32), np.ones(cfg.d_in, np.float32)
        w["out_mean"], w["out_std"] = np.zeros(cfg.d_out, np.float32), np.ones(cfg.d_out, np.float32)
        return w

    def export(self, get):
        cfg = self.cfg
        real = [cfg.d_in, *cfg.mlp_sizes, cfg.head_hidden, cfg.d_out]
        out = {}
        for i, n in enumerate(self.names):
            out[n + ".weight"] = np.ascontiguousarray(get(n + ".weight")[: real[i], : real[i + 1]].T)
            out[n + ".bias"] = get(n + ".bias")[: real[i + 1]]
        return out

    def alloc(self, B: int, train: bool, last_only: bool = False):
        cfg, dev, AT = self.cfg, self.device, self.AT
        rows = B * cfg.T if train else B  # training on as many transitions as the sequence models
        self.B, self.rows, self.train = B, rows, train
        self.xn = wp.zeros((rows, self.din_p), dtype=AT, device=dev)
        # activations: hidden layers in the GEMM dtype, output in FP32
        self.acts = [wp.zeros((rows, s), dtype=AT, device=dev) for s in self.sizes[1:-1]]
        self.out = wp.zeros((rows, self.dout_p), dtype=float, device=dev)
        self.pred = wp.zeros((B, cfg.d_out), dtype=float, device=dev)
        if train:
            self.dout = wp.zeros((rows, self.dout_p), dtype=AT, device=dev)
            self.dacts = [wp.zeros((rows, s), dtype=AT, device=dev) for s in self.sizes[1:-1]]
            self.loss = wp.zeros(1, dtype=float, device=dev)
        return self

    def forward(self, x):
        P, P16, tf, dev = self.ps.P, self.ps.P16, self.tf32, self.device
        wp.launch(normalize_input, dim=(self.rows, self.din_p), inputs=[x, self.in_mean, self.in_std, self.cfg.d_in], outputs=[self.xn], device=dev)
        h = self.xn
        for i, n in enumerate(self.names[:-1]):
            mm(h, P16[n + ".weight"], self.acts[i], bias=P16[n + ".bias"], act="relu", tf32=tf)
            h = self.acts[i]
        n = self.names[-1]
        mm(h, P16[n + ".weight"], self.out, bias=P[n + ".bias"], tf32=tf)

    def predict(self, x):
        self.forward(x)
        wp.launch(unnormalize_rows, dim=(self.B, self.cfg.d_out), inputs=[self.out, 1, 0, self.out_std, self.out_mean], outputs=[self.pred], device=self.device)
        return self.pred

    def backward(self, target):
        P16, G, tf, dev, rows = self.ps.P16, self.ps.G, self.tf32, self.device, self.rows
        self.loss.zero_()
        mse_loss_grad(self.out, target, self.cfg.d_out, self.dout, self.loss)
        dy = self.dout
        for i in reversed(range(len(self.names))):
            n = self.names[i]
            x = self.acts[i - 1] if i > 0 else self.xn
            mm(x, dy, G[n + ".weight"], trans_a=True, bias_grad=G[n + ".bias"], tf32=tf)
            if i == 0:
                break
            dx = self.dacts[i - 1]
            mm(dy, P16[n + ".weight"], dx, trans_b=True, tf32=tf)
            wp.launch(relu_backward, dim=dx.size, inputs=[dx.flatten(), x.flatten()], device=dev)
            dy = dx

    def train_step(self, x, target, lr=1e-3):
        self.forward(x)
        self.backward(target)
        adam_step(self.ps, lr=lr, max_norm=1.0)
