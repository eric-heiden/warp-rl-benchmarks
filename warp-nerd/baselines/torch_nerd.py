"""PyTorch NeRD models (transformer, MLP, LSTM) and their training / inference benchmarks.

The modules reproduce the released NeRD models (nanoGPT blocks with ``bias=False``, exact GELU, ``wte`` with bias,
``lm_head`` without bias, ``MLPDeterministic`` head; ``nn.LSTM``) so the faithful eager path matches the reference
implementation. ``--opt`` adds the inference optimizations a careful PyTorch user would apply and that the Warp
version applies too: the last transformer block, ``ln_f`` and the heads only process the last step of the window
(the earlier steps are only needed as keys and values), and the LSTM step is a fused cell (one GEMM on ``[x, h]``).

Modes: eager, ``torch.compile`` (``--compile-mode``), and either with the whole step captured in one CUDA graph.
Precision: ``fp32`` (TF32 matmuls) or ``bf16`` (autocast; FP32 parameters, optimizer and loss).

Weights are exchanged with the other frameworks as a ``{name: ndarray}`` dict in PyTorch layout (``Linear``
weights ``(out, in)``), see :func:`export_weights` / :func:`import_weights`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wnerd.config import NeRDConfig, nerd_config  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Models


class LayerNorm(nn.Module):
    """nanoGPT LayerNorm with ``bias=False``."""

    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, None, 1e-5)


ATTN = {"impl": "sdpa"}  # "sdpa" (as NeRD) or "math" (explicit softmax attention; fuses better for short windows)


def _attention(q, k, v, causal):
    if ATTN["impl"] == "sdpa":
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    s = (q @ k.transpose(-2, -1)).float() * (1.0 / math.sqrt(q.shape[-1]))
    if causal:
        T = q.shape[-2]
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        s = s.masked_fill(~mask, float("-inf"))
    return torch.softmax(s, -1).to(v.dtype) @ v


class CausalSelfAttention(nn.Module):
    def __init__(self, E, H):
        super().__init__()
        self.H = H
        self.c_attn = nn.Linear(E, 3 * E, bias=False)
        self.c_proj = nn.Linear(E, E, bias=False)

    def forward(self, x, last_only=False):
        B, T, C = x.shape
        H, D = self.H, C // self.H
        q, k, v = self.c_attn(x).split(C, dim=2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)
        if last_only:  # the last query attends to every key: no mask
            q = q[:, -1:].view(B, 1, H, D).transpose(1, 2)
            y = _attention(q, k, v, False)
            T = 1
        else:
            q = q.view(B, T, H, D).transpose(1, 2)
            y = _attention(q, k, v, True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, E):
        super().__init__()
        self.c_fc = nn.Linear(E, 4 * E, bias=False)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * E, E, bias=False)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, E, H):
        super().__init__()
        self.ln_1 = LayerNorm(E)
        self.attn = CausalSelfAttention(E, H)
        self.ln_2 = LayerNorm(E)
        self.mlp = MLP(E)

    def forward(self, x, last_only=False):
        if last_only:
            x = x[:, -1:] + self.attn(self.ln_1(x), last_only=True)
        else:
            x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class Head(nn.Module):
    """``MLPDeterministic`` with ``layer_sizes = [64]``: ``Linear -> ReLU -> Linear``."""

    def __init__(self, n_in, hidden, n_out):
        super().__init__()
        self.l1 = nn.Linear(n_in, hidden)
        self.l2 = nn.Linear(hidden, n_out)

    def forward(self, x):
        return self.l2(F.relu(self.l1(x)))


class Normalized(nn.Module):
    def __init__(self, cfg: NeRDConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("in_mean", torch.zeros(cfg.d_in))
        self.register_buffer("in_std", torch.ones(cfg.d_in))
        self.register_buffer("out_mean", torch.zeros(cfg.d_out))
        self.register_buffer("out_std", torch.ones(cfg.d_out))

    def unnormalize(self, y):
        return y * self.out_std + self.out_mean


class GPTDynamics(Normalized):
    def __init__(self, cfg: NeRDConfig):
        super().__init__(cfg)
        E, L = cfg.n_embd, cfg.n_layer
        self.wte = nn.Linear(cfg.d_in, E)
        self.wpe = nn.Embedding(cfg.block_size, E)
        self.h = nn.ModuleList([Block(E, cfg.n_head) for _ in range(L)])
        self.ln_f = LayerNorm(E)
        self.lm_head = nn.Linear(E, E, bias=False)
        self.head = Head(E, cfg.head_hidden, cfg.d_out)
        # nanoGPT initialization (the head keeps the PyTorch default, as in NeRD)
        for name, m in self.named_modules():
            if name.startswith("head"):
                continue
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * L))

    def forward(self, x, last_only=False):
        """Raw inputs ``(B, T, d_in)`` -> normalized predictions ``(B, T, d_out)`` (``(B, 1, d_out)`` if last_only)."""
        T = x.shape[1]
        h = self.wte((x - self.in_mean) / self.in_std) + self.wpe.weight[:T]
        for i, blk in enumerate(self.h):
            h = blk(h, last_only and i == len(self.h) - 1)
        return self.head(self.lm_head(self.ln_f(h)))

    def predict(self, x, last_only=False):
        """One rollout step: un-normalized prediction for the last step of each window, ``(B, d_out)``."""
        return self.unnormalize(self.forward(x, last_only)[:, -1])


class MLPDynamics(Normalized):
    def __init__(self, cfg: NeRDConfig):
        super().__init__(cfg)
        sizes = [cfg.d_in, *cfg.mlp_sizes]
        self.enc = nn.ModuleList([nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])])
        self.head = Head(sizes[-1], cfg.head_hidden, cfg.d_out)

    def forward(self, x, last_only=False):
        h = (x - self.in_mean) / self.in_std
        for lin in self.enc:
            h = F.relu(lin(h))
        return self.head(h)

    def predict(self, x, last_only=False):  # x: (B, d_in), the current step
        return self.unnormalize(self.forward(x))


class LSTMDynamics(Normalized):
    def __init__(self, cfg: NeRDConfig):
        super().__init__(cfg)
        self.lstm = nn.LSTM(cfg.d_in, cfg.lstm_hidden, cfg.lstm_layers, batch_first=True)
        self.head = Head(cfg.lstm_hidden, cfg.head_hidden, cfg.d_out)

    def forward(self, x, last_only=False):
        """Training: windows ``(B, T, d_in)`` from a zero state -> ``(B, T, d_out)``."""
        y, _ = self.lstm((x - self.in_mean) / self.in_std)
        return self.head(y)

    def step(self, x, h, c):
        """Faithful rollout step (``nn.LSTM`` on a length-1 sequence); updates the state ``(L, B, H)`` in place."""
        y, (h1, c1) = self.lstm(((x - self.in_mean) / self.in_std)[:, None], (h, c))
        h.copy_(h1)
        c.copy_(c1)
        return self.unnormalize(self.head(y[:, 0]))

    def fused_weights(self):
        """Per layer ``[W_ih | W_hh]`` (4H, in + H) and ``b_ih + b_hh`` for :meth:`step_fused`."""
        ws, bs = [], []
        for l in range(self.cfg.lstm_layers):
            w_ih, w_hh = getattr(self.lstm, f"weight_ih_l{l}"), getattr(self.lstm, f"weight_hh_l{l}")
            ws.append(torch.cat([w_ih, w_hh], 1).detach().contiguous())
            bs.append((getattr(self.lstm, f"bias_ih_l{l}") + getattr(self.lstm, f"bias_hh_l{l}")).detach())
        return ws, bs

    def step_fused(self, x, h, c, ws, bs):
        """Optimized rollout step: one GEMM per layer on ``[x, h]``; state updated in place."""
        inp = (x - self.in_mean) / self.in_std
        for l in range(self.cfg.lstm_layers):
            g = torch.addmm(bs[l], torch.cat([inp, h[l]], 1), ws[l].t())
            i, f, gg, o = g.chunk(4, 1)
            c1 = torch.sigmoid(f) * c[l] + torch.sigmoid(i) * torch.tanh(gg)
            h1 = torch.sigmoid(o) * torch.tanh(c1)
            c[l].copy_(c1)
            h[l].copy_(h1)
            inp = h1
        return self.unnormalize(self.head(inp))


MODELS = {"gpt": GPTDynamics, "mlp": MLPDynamics, "lstm": LSTMDynamics}


def build(kind: str, cfg: NeRDConfig, seed: int = 0, device="cuda"):
    torch.manual_seed(seed)
    m = MODELS[kind](cfg).to(device)
    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    with torch.no_grad():
        m.in_mean.copy_(torch.randn(cfg.d_in, generator=g))
        m.in_std.copy_(torch.rand(cfg.d_in, generator=g) * 1.5 + 0.5)
        m.out_mean.copy_(torch.randn(cfg.d_out, generator=g))
        m.out_std.copy_(torch.rand(cfg.d_out, generator=g) * 1.5 + 0.5)
    return m


# ---------------------------------------------------------------------------------------------------------------------
# Weight exchange (canonical names, PyTorch layout)


def export_weights(m) -> dict:
    out = {k: v.detach().float().cpu().numpy().copy() for k, v in m.state_dict().items()}
    return out


def import_weights(m, w: dict):
    sd = {k: torch.as_tensor(v) for k, v in w.items()}
    m.load_state_dict(sd)


# ---------------------------------------------------------------------------------------------------------------------
# Training step


class Trainer:
    """Adam (betas 0.9/0.999, as in NeRD), gradient norm clipped to 1, MSE over all the steps of the window."""

    def __init__(self, model, lr=1e-3, bf16=False, fused=True, dtype=None):
        self.model = model
        self.bf16 = bf16
        self.dtype = dtype or torch.bfloat16
        self.params = [p for p in model.parameters()]
        dev = self.params[0].device
        self.opt = torch.optim.Adam(
            self.params, lr=torch.tensor(lr, device=dev), fused=fused, capturable=True
        )
        self.loss_sum = torch.zeros((), device=dev)

    def step(self, x, y):
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.bf16):
            pred = self.model(x)
        loss = F.mse_loss(pred.float(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0, foreach=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=False)
        self.loss_sum += loss.detach()


# ---------------------------------------------------------------------------------------------------------------------
# Benchmark


def make_data(kind, cfg, B, device, seed=0, train=True):
    g = torch.Generator(device="cpu").manual_seed(seed + 7)
    if kind == "mlp" and not train:
        x = torch.randn(B, cfg.d_in, generator=g)
    elif kind == "mlp":
        x = torch.randn(B * cfg.T, cfg.d_in, generator=g)  # same number of transitions as the windows
    else:
        x = torch.randn(B, cfg.T, cfg.d_in, generator=g)
    x = x * 1.3 + 0.2
    y = torch.randn(*x.shape[:-1], cfg.d_out, generator=g)
    return x.to(device), y.to(device)


def timed(run, iters, repeats=5):
    """Median ms per call over ``repeats`` groups of ``iters`` calls (CUDA events)."""
    times = []
    for _ in range(repeats):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            run()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) / iters)
    return float(np.median(times)), times


def capture(fn, warm=3):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g.replay


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), default="gpt")
    p.add_argument("--task", choices=["train", "infer"], default="train")
    p.add_argument("--robot", default="ant")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--mode", choices=["eager", "compile", "graph", "compile+graph"], default="compile+graph")
    p.add_argument("--compile-mode", default="default")
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--opt", action="store_true", help="inference optimizations (last-step-only, fused LSTM cell)")
    p.add_argument("--attn", choices=["sdpa", "math"], default="sdpa")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--json", default=None)
    a = p.parse_args()
    ATTN["impl"] = a.attn

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    cfg = nerd_config(a.robot)
    model = build(a.model, cfg, device=dev)
    lowp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(a.precision)
    bf16 = lowp is not None
    x, y = make_data(a.model, cfg, a.batch, dev, train=a.task == "train")

    if a.task == "train":
        tr = Trainer(model, bf16=bf16, dtype=lowp)
        fn = lambda: tr.step(x, y)  # noqa: E731
    else:
        model.eval()
        L, Hd = cfg.lstm_layers, cfg.lstm_hidden
        if a.model == "lstm":
            h = torch.zeros(L, a.batch, Hd, device=dev)
            c = torch.zeros(L, a.batch, Hd, device=dev)
            xs = x[:, 0].contiguous()
            if a.opt:
                ws, bs = model.lstm_fused = model.fused_weights()

                def infer():
                    with torch.autocast("cuda", dtype=lowp or torch.float32, enabled=bf16):
                        return model.step_fused(xs, h, c, ws, bs)
            else:

                def infer():
                    with torch.autocast("cuda", dtype=lowp or torch.float32, enabled=bf16):
                        return model.step(xs, h, c)
        else:
            out = torch.empty(a.batch, cfg.d_out, device=dev)

            def infer():
                with torch.autocast("cuda", dtype=lowp or torch.float32, enabled=bf16):
                    r = model.predict(x, last_only=a.opt)
                out.copy_(r)

        def fn():
            with torch.no_grad():
                infer()

    t0 = time.perf_counter()
    step = fn
    if "compile" in a.mode:
        step = torch.compile(fn, mode=a.compile_mode if a.compile_mode != "default" else None)
    if "graph" in a.mode:
        run = capture(step)
    else:
        run = step
        for _ in range(3):
            run()
    torch.cuda.synchronize()
    setup = time.perf_counter() - t0
    for _ in range(5):
        run()
    ms, times = timed(run, a.iters)
    rows = a.batch * (cfg.T if a.task == "train" else 1)
    rec = {
        "framework": "torch",
        "model": a.model,
        "task": a.task,
        "robot": a.robot,
        "batch": a.batch,
        "mode": a.mode + (f"[{a.compile_mode}]" if a.compile_mode != "default" and "compile" in a.mode else ""),
        "precision": a.precision,
        "opt": a.opt,
        "attn": a.attn,
        "ms": ms,
        "times": times,
        "setup_s": setup,
        "transitions_per_s": rows / ms * 1e3,
    }
    print(json.dumps({k: v for k, v in rec.items() if k != "times"}))
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
