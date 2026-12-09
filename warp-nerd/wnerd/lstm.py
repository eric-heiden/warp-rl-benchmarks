"""NeRD LSTM baseline in Warp (PyTorch ``nn.LSTM`` semantics, gate order i, f, g, o) + the NeRD output head.

Training (windows of T steps from a zero state, time-major rows ``t * B + b``): per layer, the input projection of
all the steps is one GEMM (``X @ W_ih + b_ih + b_hh``); each step then adds ``h_{t-1} @ W_hh`` into its slice
(GEMM with ``beta = 1``) and a fused cell kernel applies the gates. Backpropagation through time runs one GEMM
(``dG_t @ W_hh^T``) and one fused cell-backward kernel per step; the weight gradients of all the steps are two
GEMMs per layer after the loop.

Rollout (one step, carried state): per layer one GEMM on ``[x | h]`` (the input and the recurrent state share one
buffer, the weights are stored stacked ``[W_ih; W_hh]``) and one cell kernel that writes the new ``h`` both into
its own recurrent slot and into the next layer's input slot.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from .common import ParamSet, mse_loss_grad, adam_step, mm, normalize_input, pad_to, relu_backward, unnormalize_rows
from .config import NeRDConfig


@wp.func
def _sig(x: float):
    if x < 0.0:
        e = wp.exp(x)
        return e / (1.0 + e)
    return 1.0 / (1.0 + wp.exp(-x))


@wp.kernel
def _bias_sum(a: wp.array[float], b: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = a[i] + b[i]


@wp.kernel
def _copy1d(src: wp.array[float], dst: wp.array[float]):
    i = wp.tid()
    dst[i] = src[i]


@wp.kernel
def _normalize_time_major(
    x: wp.array2d[float], mean: wp.array[float], std: wp.array[float], n_in: int, B: int, T: int, xn: wp.array2d[Any]
):
    # x: (B * T, n_in) batch-major -> xn: (T * B, n_pad) time-major
    r, j = wp.tid()
    t = r // B
    b = r - t * B
    v = float(0.0)
    if j < n_in:
        v = (x[b * T + t, j] - mean[j]) / std[j]
    xn[r, j] = xn.dtype(v)


@wp.kernel
def _cell_forward(
    G: wp.array2d[float],  # (B, 4H) pre-activations in, activated gates out (kept for the backward pass)
    c_prev: wp.array2d[float],
    has_prev: int,
    H: int,
    c: wp.array2d[float],
    h: wp.array2d[Any],
    h2: wp.array2d[Any],  # optional second destination of h (or empty)
):
    b, j = wp.tid()
    gi = _sig(G[b, j])
    gf = _sig(G[b, H + j])
    gg = wp.tanh(G[b, 2 * H + j])
    go = _sig(G[b, 3 * H + j])
    cp = float(0.0)
    if has_prev != 0:
        cp = c_prev[b, j]
    cn = gf * cp + gi * gg
    hn = go * wp.tanh(cn)
    G[b, j] = gi
    G[b, H + j] = gf
    G[b, 2 * H + j] = gg
    G[b, 3 * H + j] = go
    c[b, j] = cn
    h[b, j] = h.dtype(hn)
    if h2.shape[0] > 0:
        h2[b, j] = h2.dtype(hn)


@wp.kernel
def _cell_backward(
    A: wp.array2d[float],  # (B, 4H) activated gates of step t
    c: wp.array2d[float],  # c_t
    c_prev: wp.array2d[float],  # c_{t-1}
    has_prev: int,
    dh_above: wp.array2d[Any],  # gradient from the layer above / the head at step t
    dh_rec: wp.array2d[float],  # gradient through h_t from step t + 1 (dG_{t+1} @ W_hh^T)
    has_next: int,
    H: int,
    dc: wp.array2d[float],  # in: from step t + 1 (ignored if not has_next), out: d loss / d c_{t-1}
    dG: wp.array2d[Any],  # (B, 4H) pre-activation gradients
):
    b, j = wp.tid()
    gi = A[b, j]
    gf = A[b, H + j]
    gg = A[b, 2 * H + j]
    go = A[b, 3 * H + j]
    dh = float(dh_above[b, j])
    dcn = float(0.0)
    if has_next != 0:
        dh += dh_rec[b, j]
        dcn = dc[b, j]
    tc = wp.tanh(c[b, j])
    dcn += dh * go * (1.0 - tc * tc)
    cp = float(0.0)
    if has_prev != 0:
        cp = c_prev[b, j]
    dG[b, j] = dG.dtype(dcn * gg * gi * (1.0 - gi))
    dG[b, H + j] = dG.dtype(dcn * cp * gf * (1.0 - gf))
    dG[b, 2 * H + j] = dG.dtype(dcn * gi * (1.0 - gg * gg))
    dG[b, 3 * H + j] = dG.dtype(dh * tc * go * (1.0 - go))
    dc[b, j] = dcn * gf


class WarpLSTM:
    def __init__(self, cfg: NeRDConfig, weights: dict | None = None, precision="fp32", device="cuda:0", seed=0):
        self.cfg, self.device = cfg, device
        self.lowp = precision in ("bf16", "fp16")
        self.AT = {"bf16": wp.bfloat16, "fp16": wp.float16}.get(precision, wp.float32)
        self.tf32 = True
        H, L = cfg.lstm_hidden, cfg.lstm_layers
        self.din_p = pad_to(cfg.d_in, 8)
        self.dout_p = pad_to(cfg.d_out, 8)
        self.in_p = [self.din_p] + [H] * (L - 1)
        self.in_real = [cfg.d_in] + [H] * (L - 1)
        if weights is None:
            weights = self._random_weights(seed)
        w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        ps = ParamSet(device)
        for l in range(L):
            W = np.zeros((self.in_p[l] + H, 4 * H), np.float32)  # [W_ih^T; W_hh^T]
            W[: self.in_real[l]] = w[f"lstm.weight_ih_l{l}"].T
            W[self.in_p[l] :] = w[f"lstm.weight_hh_l{l}"].T
            ps.add(f"W{l}", W.shape, W)
            ps.add(f"lstm.bias_ih_l{l}", (4 * H,), w[f"lstm.bias_ih_l{l}"])
            ps.add(f"lstm.bias_hh_l{l}", (4 * H,), w[f"lstm.bias_hh_l{l}"])
        ps.add("head.l1.weight", (H, cfg.head_hidden), w["head.l1.weight"].T)
        ps.add("head.l1.bias", (cfg.head_hidden,), w["head.l1.bias"])
        W2 = np.zeros((cfg.head_hidden, self.dout_p), np.float32)
        W2[:, : cfg.d_out] = w["head.l2.weight"].T
        b2 = np.zeros(self.dout_p, np.float32)
        b2[: cfg.d_out] = w["head.l2.bias"]
        ps.add("head.l2.weight", W2.shape, W2)
        ps.add("head.l2.bias", b2.shape, b2)
        self.ps = ps.finalize(self.AT if self.lowp else None)
        arr = lambda k: wp.array(w[k], dtype=float, device=device)  # noqa: E731
        self.in_mean, self.in_std = arr("in_mean"), arr("in_std")
        self.out_mean, self.out_std = arr("out_mean"), arr("out_std")
        self.bsum = [wp.zeros(4 * H, dtype=float, device=device) for _ in range(L)]

    def _random_weights(self, seed):
        cfg, H = self.cfg, self.cfg.lstm_hidden
        rng = np.random.default_rng(seed)
        u = lambda *s: rng.uniform(-1 / np.sqrt(H), 1 / np.sqrt(H), s).astype(np.float32)  # noqa: E731
        w = {}
        for l in range(cfg.lstm_layers):
            w[f"lstm.weight_ih_l{l}"] = u(4 * H, self.in_real[l])
            w[f"lstm.weight_hh_l{l}"] = u(4 * H, H)
            w[f"lstm.bias_ih_l{l}"] = u(4 * H)
            w[f"lstm.bias_hh_l{l}"] = u(4 * H)
        w["head.l1.weight"] = u(cfg.head_hidden, H)
        w["head.l1.bias"] = u(cfg.head_hidden)
        w["head.l2.weight"] = u(cfg.d_out, cfg.head_hidden)
        w["head.l2.bias"] = u(cfg.d_out)
        w["in_mean"], w["in_std"] = np.zeros(cfg.d_in, np.float32), np.ones(cfg.d_in, np.float32)
        w["out_mean"], w["out_std"] = np.zeros(cfg.d_out, np.float32), np.ones(cfg.d_out, np.float32)
        return w

    def export(self, get):
        cfg = self.cfg
        out = {}
        for l in range(cfg.lstm_layers):
            W = get(f"W{l}")
            out[f"lstm.weight_ih_l{l}"] = np.ascontiguousarray(W[: self.in_real[l]].T)
            out[f"lstm.weight_hh_l{l}"] = np.ascontiguousarray(W[self.in_p[l] :].T)
            out[f"lstm.bias_ih_l{l}"] = get(f"lstm.bias_ih_l{l}")
            out[f"lstm.bias_hh_l{l}"] = get(f"lstm.bias_hh_l{l}")
        out["head.l1.weight"] = np.ascontiguousarray(get("head.l1.weight").T)
        out["head.l1.bias"] = get("head.l1.bias")
        out["head.l2.weight"] = np.ascontiguousarray(get("head.l2.weight")[:, : cfg.d_out].T)
        out["head.l2.bias"] = get("head.l2.bias")[: cfg.d_out]
        return out

    def _w(self, l, part, lowp=True):
        P = self.ps.P16 if lowp else self.ps.P
        W = P[f"W{l}"]
        return W[: self.in_p[l]] if part == "ih" else W[self.in_p[l] :]

    def _update_bias(self):
        P = self.ps.P
        for l in range(self.cfg.lstm_layers):
            wp.launch(_bias_sum, dim=self.bsum[l].shape[0], inputs=[P[f"lstm.bias_ih_l{l}"], P[f"lstm.bias_hh_l{l}"]], outputs=[self.bsum[l]], device=self.device)

    # ---------------------------------------------------------------------------------------------------------------

    def alloc(self, B: int, train: bool, last_only: bool = False):
        cfg, dev, AT = self.cfg, self.device, self.AT
        H, L, T, Hd = cfg.lstm_hidden, cfg.lstm_layers, cfg.T, cfg.head_hidden
        self.B, self.train = B, train
        z = lambda *s, dt=AT: wp.zeros(s, dtype=dt, device=dev)  # noqa: E731
        if train:
            N = B * T
            self.N = N
            self.xn = z(N, self.din_p)
            self.Gs = [z(N, 4 * H, dt=float) for _ in range(L)]  # pre-activations -> activated gates
            self.Cs = [z(N, H, dt=float) for _ in range(L)]
            self.Hs = [z(N, H) for _ in range(L)]  # layer outputs (time-major)
            self.p = z(N, Hd)
            self.out = z(N, self.dout_p, dt=float)
            self.dout = z(N, self.dout_p)
            self.dp = z(N, Hd)
            self.dHs = [z(N, H) for _ in range(L)]  # d loss / d layer output
            self.dG = z(N, 4 * H)
            self.dh_rec = z(B, H, dt=float)
            self.dc = z(B, H, dt=float)
            self.loss = z(1, dt=float)
        else:
            # per layer [x | h] buffers; the cell writes h into its own slot and the next layer's input slot
            self.XH = [z(B, self.in_p[l] + H) for l in range(L)]
            self.c = [z(B, H, dt=float) for _ in range(L)]
            self.G = z(B, 4 * H, dt=float)
            self.hl = z(B, H)
            self.p = z(B, Hd)
            self.out = z(B, self.dout_p, dt=float)
            self.pred = z(B, cfg.d_out, dt=float)
            self._update_bias()
        return self

    def reset_state(self):
        for l in range(self.cfg.lstm_layers):
            self.XH[l].zero_()
            self.c[l].zero_()

    def state_numpy(self):
        return np.stack([self.XH[l].numpy()[:, self.in_p[l] :] for l in range(self.cfg.lstm_layers)]), np.stack(
            [c.numpy() for c in self.c]
        )

    def out_numpy(self):
        """Training outputs reordered to batch-major ``(B * T, d_out)``."""
        cfg = self.cfg
        o = self.out.numpy()[:, : cfg.d_out].reshape(cfg.T, self.B, cfg.d_out)
        return o.transpose(1, 0, 2).reshape(-1, cfg.d_out)

    # ---------------------------------------------------------------------------------------------------------------

    def predict(self, x):
        """One rollout step: ``x`` (B, d_in) raw inputs; the recurrent state is carried in place."""
        cfg, P, P16, tf, dev, B = self.cfg, self.ps.P, self.ps.P16, self.tf32, self.device, self.B
        H, L = cfg.lstm_hidden, cfg.lstm_layers
        wp.launch(normalize_input, dim=(B, self.din_p), inputs=[x, self.in_mean, self.in_std, cfg.d_in], outputs=[self.XH[0][:, : self.din_p]], device=dev)
        for l in range(L):
            mm(self.XH[l], P16[f"W{l}"], self.G, bias=self.bsum[l], tf32=tf)
            nxt = self.XH[l + 1][:, :H] if l + 1 < L else self.hl
            wp.launch(_cell_forward, dim=(B, H), inputs=[self.G, self.c[l], 1, H], outputs=[self.c[l], self.XH[l][:, self.in_p[l] :], nxt], device=dev)
        mm(self.hl, P16["head.l1.weight"], self.p, bias=P16["head.l1.bias"], act="relu", tf32=tf)
        mm(self.p, P16["head.l2.weight"], self.out, bias=P["head.l2.bias"], tf32=tf)
        wp.launch(unnormalize_rows, dim=(B, cfg.d_out), inputs=[self.out, 1, 0, self.out_std, self.out_mean], outputs=[self.pred], device=dev)
        return self.pred

    def forward(self, x):
        """Training forward of ``B`` windows ``x`` (B * T, d_in) from a zero state; ``self.out`` is time-major."""
        cfg, P, P16, tf, dev, B = self.cfg, self.ps.P, self.ps.P16, self.tf32, self.device, self.B
        H, L, T = cfg.lstm_hidden, cfg.lstm_layers, cfg.T
        self._update_bias()
        wp.launch(_normalize_time_major, dim=(self.N, self.din_p), inputs=[x, self.in_mean, self.in_std, cfg.d_in, B, T], outputs=[self.xn], device=dev)
        empty = wp.empty((0, 0), dtype=self.AT, device=dev)
        inp = self.xn
        for l in range(L):
            G, C, Hs = self.Gs[l], self.Cs[l], self.Hs[l]
            mm(inp, self._w(l, "ih"), G, bias=self.bsum[l], tf32=tf)
            for t in range(T):
                Gt = G[t * B : (t + 1) * B]
                if t > 0:
                    mm(Hs[(t - 1) * B : t * B], self._w(l, "hh"), Gt, beta=1.0, tf32=tf)
                cp = C[(t - 1) * B : t * B] if t > 0 else C[0:B]
                wp.launch(_cell_forward, dim=(B, H), inputs=[Gt, cp, int(t > 0), H], outputs=[C[t * B : (t + 1) * B], Hs[t * B : (t + 1) * B], empty], device=dev)
            inp = Hs
        mm(inp, P16["head.l1.weight"], self.p, bias=P16["head.l1.bias"], act="relu", tf32=tf)
        mm(self.p, P16["head.l2.weight"], self.out, bias=P["head.l2.bias"], tf32=tf)

    def backward(self, target):
        cfg, P16, G, tf, dev, B, N = self.cfg, self.ps.P16, self.ps.G, self.tf32, self.device, self.B, self.N
        H, L, T = cfg.lstm_hidden, cfg.lstm_layers, cfg.T
        self.loss.zero_()
        mse_loss_grad(self.out, target, cfg.d_out, self.dout, self.loss, B=B, T=T, time_major=True)
        mm(self.p, self.dout, G["head.l2.weight"], trans_a=True, bias_grad=G["head.l2.bias"], tf32=tf)
        top = self.Hs[L - 1]
        mm(self.dout, P16["head.l2.weight"], self.dp, trans_b=True, tf32=tf)
        wp.launch(relu_backward, dim=self.dp.size, inputs=[self.dp.flatten(), self.p.flatten()], device=dev)
        mm(top, self.dp, G["head.l1.weight"], trans_a=True, bias_grad=G["head.l1.bias"], tf32=tf)
        mm(self.dp, P16["head.l1.weight"], self.dHs[L - 1], trans_b=True, tf32=tf)
        for l in reversed(range(L)):
            A, C, Hs, dH = self.Gs[l], self.Cs[l], self.Hs[l], self.dHs[l]
            for t in reversed(range(T)):
                sl = slice(t * B, (t + 1) * B)
                cp = C[(t - 1) * B : t * B] if t > 0 else C[0:B]
                wp.launch(
                    _cell_backward, dim=(B, H),
                    inputs=[A[sl], C[sl], cp, int(t > 0), dH[sl], self.dh_rec, int(t < T - 1), H],
                    outputs=[self.dc, self.dG[sl]], device=dev,
                )
                if t > 0:
                    mm(self.dG[sl], self._w(l, "hh"), self.dh_rec, trans_b=True, tf32=tf)
            Wg = G[f"W{l}"]
            inp = self.Hs[l - 1] if l > 0 else self.xn
            mm(inp, self.dG, Wg[: self.in_p[l]], trans_a=True, bias_grad=G[f"lstm.bias_ih_l{l}"], tf32=tf)
            mm(Hs[: (T - 1) * B], self.dG[B:], Wg[self.in_p[l] :], trans_a=True, tf32=tf)
            wp.launch(_copy1d, dim=4 * H, inputs=[G[f"lstm.bias_ih_l{l}"]], outputs=[G[f"lstm.bias_hh_l{l}"]], device=dev)
            if l > 0:
                mm(self.dG, self._w(l, "ih"), self.dHs[l - 1], trans_b=True, tf32=tf)

    def train_step(self, x, target, lr=1e-3):
        self.forward(x)
        self.backward(target)
        adam_step(self.ps, lr=lr, max_norm=1.0)
