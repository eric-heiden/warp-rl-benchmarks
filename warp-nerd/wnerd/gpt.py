"""NeRD transformer (nanoGPT dynamics model) in Warp: cuBLASLt GEMMs (``warp_nn.linalg.gemm``) + fused kernels, hand-written
backward pass, Adam with gradient clipping; a training step or a rollout step is one CUDA graph.

Weights are stored ``(in, out)`` (``y = x @ W``) in one flat :class:`ParamSet`; the input features and the outputs
are zero-padded to multiples of 8 (aligned GEMM operands), which does not change the function.

Per block (N = B * T rows): ``qkv = z1 @ W_attn`` -> fused attention -> ``@ W_proj`` -> fused residual add +
LayerNorm 2 -> ``@ W_fc`` -> exact GELU -> ``@ W_fc2`` -> fused residual add + next LayerNorm. Precision ``fp32``
(TF32 GEMMs) or ``bf16`` (BF16 GEMM operands and activations, FP32 residual stream, norms, softmax, parameters,
optimizer and loss), like PyTorch autocast.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .attention import attention_backward, attention_forward, attention_forward_last
from .common import (
    ParamSet,
    adam_step,
    gelu_backward,
    gelu_forward,
    mm,
    mse_loss_grad,
    normalize_input,
    pad_to,
    relu_backward,
    time_colsum,
    unnormalize_rows,
)
from .config import NeRDConfig
from .norm import ADD_POS, ADD_ROWS, norm_backward, norm_forward


def _transposed_names(cfg: NeRDConfig):
    names = ["wte.weight", "lm_head.weight", "head.l1.weight", "head.l2.weight"]
    for l in range(cfg.n_layer):
        names += [f"h.{l}.attn.c_attn.weight", f"h.{l}.attn.c_proj.weight", f"h.{l}.mlp.c_fc.weight", f"h.{l}.mlp.c_proj.weight"]
    return names


class WarpGPT:
    def __init__(self, cfg: NeRDConfig, weights: dict | None = None, precision="fp32", device="cuda:0", seed=0):
        self.cfg = cfg
        self.device = device
        self.lowp = precision in ("bf16", "fp16")
        self.AT = {"bf16": wp.bfloat16, "fp16": wp.float16}.get(precision, wp.float32)
        self.tf32 = True
        E, L = cfg.n_embd, cfg.n_layer
        self.din_p = pad_to(cfg.d_in, 8)
        self.dout_p = pad_to(cfg.d_out, 8)
        if weights is None:
            weights = self._random_weights(seed)
        w = self._to_internal(weights)
        ps = ParamSet(device)
        for l in range(L):
            ps.add(f"h.{l}.ln_1.weight", (E,), w[f"h.{l}.ln_1.weight"], atomic=True)
            ps.add(f"h.{l}.ln_2.weight", (E,), w[f"h.{l}.ln_2.weight"], atomic=True)
        ps.add("ln_f.weight", (E,), w["ln_f.weight"], atomic=True)
        ps.add("wpe.weight", (cfg.block_size, E), w["wpe.weight"], atomic=True)
        ps.add("wte.weight", (self.din_p, E), w["wte.weight"])
        ps.add("wte.bias", (E,), w["wte.bias"])
        for l in range(L):
            ps.add(f"h.{l}.attn.c_attn.weight", (E, 3 * E), w[f"h.{l}.attn.c_attn.weight"])
            ps.add(f"h.{l}.attn.c_proj.weight", (E, E), w[f"h.{l}.attn.c_proj.weight"])
            ps.add(f"h.{l}.mlp.c_fc.weight", (E, 4 * E), w[f"h.{l}.mlp.c_fc.weight"])
            ps.add(f"h.{l}.mlp.c_proj.weight", (4 * E, E), w[f"h.{l}.mlp.c_proj.weight"])
        ps.add("lm_head.weight", (E, E), w["lm_head.weight"])
        ps.add("head.l1.weight", (E, cfg.head_hidden), w["head.l1.weight"])
        ps.add("head.l1.bias", (cfg.head_hidden,), w["head.l1.bias"])
        ps.add("head.l2.weight", (cfg.head_hidden, self.dout_p), w["head.l2.weight"])
        ps.add("head.l2.bias", (self.dout_p,), w["head.l2.bias"])
        self.ps = ps.finalize(self.AT if self.lowp else None)
        arr = lambda k: wp.array(np.asarray(weights[k], np.float32), dtype=float, device=device)  # noqa: E731
        self.in_mean, self.in_std = arr("in_mean"), arr("in_std")
        self.out_mean, self.out_std = arr("out_mean"), arr("out_std")
        self.B = None

    # ---------------------------------------------------------------------------------------------------------------
    # weights

    def _random_weights(self, seed):
        cfg, E = self.cfg, self.cfg.n_embd
        rng = np.random.default_rng(seed)
        n = lambda *s, std=0.02: (rng.standard_normal(s) * std).astype(np.float32)  # noqa: E731
        w = {"wte.weight": n(E, cfg.d_in), "wte.bias": np.zeros(E, np.float32), "wpe.weight": n(cfg.block_size, E)}
        for l in range(cfg.n_layer):
            w[f"h.{l}.ln_1.weight"] = np.ones(E, np.float32)
            w[f"h.{l}.ln_2.weight"] = np.ones(E, np.float32)
            w[f"h.{l}.attn.c_attn.weight"] = n(3 * E, E)
            w[f"h.{l}.attn.c_proj.weight"] = n(E, E)
            w[f"h.{l}.mlp.c_fc.weight"] = n(4 * E, E)
            w[f"h.{l}.mlp.c_proj.weight"] = n(E, 4 * E)
        w["ln_f.weight"] = np.ones(E, np.float32)
        w["lm_head.weight"] = n(E, E)
        w["head.l1.weight"] = n(cfg.head_hidden, E, std=0.05)
        w["head.l1.bias"] = np.zeros(cfg.head_hidden, np.float32)
        w["head.l2.weight"] = n(cfg.d_out, cfg.head_hidden, std=0.1)
        w["head.l2.bias"] = np.zeros(cfg.d_out, np.float32)
        w["in_mean"], w["in_std"] = np.zeros(cfg.d_in, np.float32), np.ones(cfg.d_in, np.float32)
        w["out_mean"], w["out_std"] = np.zeros(cfg.d_out, np.float32), np.ones(cfg.d_out, np.float32)
        return w

    def _to_internal(self, weights):
        """PyTorch layout -> (in, out) layout with padded input / output features."""
        cfg = self.cfg
        w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        for k in _transposed_names(cfg):
            w[k] = np.ascontiguousarray(w[k].T)
        wte = np.zeros((self.din_p, cfg.n_embd), np.float32)
        wte[: cfg.d_in] = w["wte.weight"]
        w["wte.weight"] = wte
        w2 = np.zeros((cfg.head_hidden, self.dout_p), np.float32)
        w2[:, : cfg.d_out] = w["head.l2.weight"]
        w["head.l2.weight"] = w2
        b2 = np.zeros(self.dout_p, np.float32)
        b2[: cfg.d_out] = w["head.l2.bias"]
        w["head.l2.bias"] = b2
        return w

    def _to_torch(self, get):
        cfg = self.cfg
        out = {}
        for name in self.ps.offsets:
            a = get(name)
            if name == "wte.weight":
                a = a[: cfg.d_in]
            elif name == "head.l2.weight":
                a = a[:, : cfg.d_out]
            elif name == "head.l2.bias":
                a = a[: cfg.d_out]
            if name in _transposed_names(cfg):
                a = a.T
            out[name] = np.ascontiguousarray(a)
        return out

    def export_weights(self):
        w = self._to_torch(self.ps.numpy)
        w.update(in_mean=self.in_mean.numpy(), in_std=self.in_std.numpy())
        w.update(out_mean=self.out_mean.numpy(), out_std=self.out_std.numpy())
        return w

    def export_grads(self):
        return self._to_torch(self.ps.grad_numpy)

    # ---------------------------------------------------------------------------------------------------------------
    # buffers

    def alloc(self, B: int, train: bool, last_only: bool = False):
        cfg, dev, AT = self.cfg, self.device, self.AT
        E, L, T, Hd = cfg.n_embd, cfg.n_layer, cfg.T, cfg.head_hidden
        N = B * T
        self.B, self.N, self.train, self.last_only = B, N, train, last_only
        z = lambda *s, dt=AT: wp.zeros(s, dtype=dt, device=dev)  # noqa: E731
        per = (lambda f: [f() for _ in range(L)]) if train else (lambda f: [f()] * L)
        self.xn = z(N, self.din_p)
        self.e = z(N, E, dt=float)
        if train:
            self.H = [z(N, E, dt=float) for _ in range(2 * L + 1)]
            self.mean = [z(N, dt=float) for _ in range(2 * L + 1)]
            self.rstd = [z(N, dt=float) for _ in range(2 * L + 1)]
        else:
            h, m, r = z(N, E, dt=float), z(N, dt=float), z(N, dt=float)
            self.H, self.mean, self.rstd = [h] * (2 * L + 1), [m] * (2 * L + 1), [r] * (2 * L + 1)
        self.z1 = per(lambda: z(N, E))
        self.z2 = per(lambda: z(N, E))
        self.qkv = per(lambda: z(N, 3 * E))
        self.P = per(lambda: z(N * cfg.n_head * T, dt=float)) if train else [None] * L
        self.y = per(lambda: z(N, E))
        self.u = per(lambda: z(N, 4 * E))
        self.g = per(lambda: z(N, 4 * E))
        self.dproj = z(N, E)
        self.dm = z(N, E)
        R = B if last_only else N
        self.zf = z(R, E)
        self.f = z(R, E)
        self.p = z(R, Hd)
        self.out = z(R, self.dout_p, dt=float)
        self.pred = z(B, cfg.d_out, dt=float)
        if last_only:
            self.y_l, self.dproj_l, self.z2_l, self.dm_l = z(B, E), z(B, E), z(B, E), z(B, E)
            self.h_l = z(B, E, dt=float)
            self.u_l, self.g_l = z(B, 4 * E), z(B, 4 * E)
            self.mean_l, self.rstd_l = z(B, dt=float), z(B, dt=float)
        if train:
            self.dout = z(N, self.dout_p)
            self.dp = z(N, Hd)
            self.df = z(N, E)
            self.dzf = z(N, E)
            self.dh = z(N, E, dt=float)
            self.dh16 = z(N, E) if self.lowp else self.dh
            self.dg = z(N, 4 * E)
            self.dz = z(N, E)
            self.dy = z(N, E)
            self.dqkv = z(N, 3 * E)
            self.loss = z(1, dt=float)
        return self

    # ---------------------------------------------------------------------------------------------------------------
    # forward / backward

    def forward(self, x):
        """``x``: raw inputs ``(B * T, d_in)`` FP32. Fills ``self.out`` (normalized predictions)."""
        cfg, P, P16, tf = self.cfg, self.ps.P, self.ps.P16, self.tf32
        E, L, T, H, D = cfg.n_embd, cfg.n_layer, cfg.T, cfg.n_head, cfg.head_dim
        B, N = self.B, self.N
        dev = self.device
        wp.launch(normalize_input, dim=(N, self.din_p), inputs=[x, self.in_mean, self.in_std, cfg.d_in], outputs=[self.xn], device=dev)
        mm(self.xn, P16["wte.weight"], self.e, bias=P["wte.bias"], tf32=tf)
        norm_forward(self.e, P["h.0.ln_1.weight"], self.z1[0], self.mean[0], self.rstd[0], h=self.H[0], b=P["wpe.weight"], add=ADD_POS, T=T)
        for l in range(L):
            pre = f"h.{l}."
            mm(self.z1[l], P16[pre + "attn.c_attn.weight"], self.qkv[l], tf32=tf)
            if self.last_only and l == L - 1:
                self._last_block(l)
                return
            attention_forward(self.qkv[l], self.y[l], self.P[l], B, T, H, D)
            mm(self.y[l], P16[pre + "attn.c_proj.weight"], self.dproj, tf32=tf)
            norm_forward(
                self.H[2 * l], P[pre + "ln_2.weight"], self.z2[l], self.mean[2 * l + 1], self.rstd[2 * l + 1],
                h=self.H[2 * l + 1], b=self.dproj, add=ADD_ROWS,
            )
            mm(self.z2[l], P16[pre + "mlp.c_fc.weight"], self.u[l], tf32=tf)
            wp.launch(gelu_forward, dim=N * 4 * E, inputs=[self.u[l].flatten()], outputs=[self.g[l].flatten()], device=dev)
            mm(self.g[l], P16[pre + "mlp.c_proj.weight"], self.dm, tf32=tf)
            last = l == L - 1
            norm_forward(
                self.H[2 * l + 1], P["ln_f.weight" if last else f"h.{l + 1}.ln_1.weight"],
                self.zf if last else self.z1[l + 1], self.mean[2 * l + 2], self.rstd[2 * l + 2],
                h=self.H[2 * l + 2], b=self.dm, add=ADD_ROWS,
            )
        self._head()

    def _last_block(self, l):
        cfg, P, P16, tf = self.cfg, self.ps.P, self.ps.P16, self.tf32
        E, T, H, D, B = cfg.n_embd, cfg.T, cfg.n_head, cfg.head_dim, self.B
        pre = f"h.{l}."
        attention_forward_last(self.qkv[l], self.y_l, B, T, H, D)
        mm(self.y_l, P16[pre + "attn.c_proj.weight"], self.dproj_l, tf32=tf)
        norm_forward(
            self.H[2 * l], P[pre + "ln_2.weight"], self.z2_l, self.mean_l, self.rstd_l,
            h=self.h_l, b=self.dproj_l, add=ADD_ROWS, a_stride=T, a_off=T - 1,
        )
        mm(self.z2_l, P16[pre + "mlp.c_fc.weight"], self.u_l, tf32=tf)
        wp.launch(gelu_forward, dim=B * 4 * E, inputs=[self.u_l.flatten()], outputs=[self.g_l.flatten()], device=self.device)
        mm(self.g_l, P16[pre + "mlp.c_proj.weight"], self.dm_l, tf32=tf)
        norm_forward(self.h_l, P["ln_f.weight"], self.zf, self.mean_l, self.rstd_l, h=self.h_l, b=self.dm_l, add=ADD_ROWS)
        self._head()

    def _head(self):
        P, P16, tf = self.ps.P, self.ps.P16, self.tf32
        mm(self.zf, P16["lm_head.weight"], self.f, tf32=tf)
        mm(self.f, P16["head.l1.weight"], self.p, bias=P16["head.l1.bias"], act="relu", tf32=tf)
        mm(self.p, P16["head.l2.weight"], self.out, bias=P["head.l2.bias"], tf32=tf)

    def predict(self, x):
        """One rollout step: ``self.pred`` (B, d_out) = un-normalized prediction for the last step of each window."""
        self.forward(x)
        T = self.cfg.T
        stride, off = (1, 0) if self.last_only else (T, T - 1)
        wp.launch(
            unnormalize_rows, dim=(self.B, self.cfg.d_out),
            inputs=[self.out, stride, off, self.out_std, self.out_mean], outputs=[self.pred], device=self.device,
        )
        return self.pred

    def backward(self, target):
        """Gradients of the MSE between ``self.out`` and ``target`` (B * T, d_out) into ``self.ps.g``."""
        cfg, P, P16, G, tf = self.cfg, self.ps.P, self.ps.P16, self.ps.G, self.tf32
        E, L, T, H, D = cfg.n_embd, cfg.n_layer, cfg.T, cfg.n_head, cfg.head_dim
        B, N, dev = self.B, self.N, self.device
        lowp = self.dh16 if self.lowp else None
        self.ps.zero_atomic_grads()
        self.loss.zero_()
        mse_loss_grad(self.out, target, cfg.d_out, self.dout, self.loss)
        mm(self.p, self.dout, G["head.l2.weight"], trans_a=True, bias_grad=G["head.l2.bias"], tf32=tf)
        mm(self.dout, P16["head.l2.weight"], self.dp, trans_b=True, tf32=tf)
        wp.launch(relu_backward, dim=N * cfg.head_hidden, inputs=[self.dp.flatten(), self.p.flatten()], device=dev)
        mm(self.f, self.dp, G["head.l1.weight"], trans_a=True, bias_grad=G["head.l1.bias"], tf32=tf)
        mm(self.dp, P16["head.l1.weight"], self.df, trans_b=True, tf32=tf)
        mm(self.zf, self.df, G["lm_head.weight"], trans_a=True, tf32=tf)
        mm(self.df, P16["lm_head.weight"], self.dzf, trans_b=True, tf32=tf)
        norm_backward(self.dzf, self.H[2 * L], self.mean[2 * L], self.rstd[2 * L], P["ln_f.weight"], self.dh, G["ln_f.weight"], dh_lowp=lowp, accumulate=False)
        for l in reversed(range(L)):
            pre = f"h.{l}."
            mm(self.g[l], self.dh16, G[pre + "mlp.c_proj.weight"], trans_a=True, tf32=tf)
            mm(self.dh16, P16[pre + "mlp.c_proj.weight"], self.dg, trans_b=True, tf32=tf)
            wp.launch(gelu_backward, dim=N * 4 * E, inputs=[self.dg.flatten(), self.u[l].flatten()], device=dev)
            mm(self.z2[l], self.dg, G[pre + "mlp.c_fc.weight"], trans_a=True, tf32=tf)
            mm(self.dg, P16[pre + "mlp.c_fc.weight"], self.dz, trans_b=True, tf32=tf)
            k = 2 * l + 1
            norm_backward(self.dz, self.H[k], self.mean[k], self.rstd[k], P[pre + "ln_2.weight"], self.dh, G[pre + "ln_2.weight"], dh_lowp=lowp)
            mm(self.y[l], self.dh16, G[pre + "attn.c_proj.weight"], trans_a=True, tf32=tf)
            mm(self.dh16, P16[pre + "attn.c_proj.weight"], self.dy, trans_b=True, tf32=tf)
            attention_backward(self.qkv[l], self.y[l], self.dy, self.P[l], self.dqkv, B, T, H, D)
            mm(self.z1[l], self.dqkv, G[pre + "attn.c_attn.weight"], trans_a=True, tf32=tf)
            mm(self.dqkv, P16[pre + "attn.c_attn.weight"], self.dz, trans_b=True, tf32=tf)
            k = 2 * l
            norm_backward(self.dz, self.H[k], self.mean[k], self.rstd[k], P[pre + "ln_1.weight"], self.dh, G[pre + "ln_1.weight"], dh_lowp=lowp)
        chunk = 64
        wp.launch(time_colsum, dim=((B + chunk - 1) // chunk, T, E), inputs=[self.dh, T, chunk, B], outputs=[G["wpe.weight"]], device=dev)
        mm(self.xn, self.dh16, G["wte.weight"], trans_a=True, bias_grad=G["wte.bias"], tf32=tf)

    def train_step(self, x, target, lr=1e-3):
        self.forward(x)
        self.backward(target)
        adam_step(self.ps, lr=lr, max_norm=1.0)
