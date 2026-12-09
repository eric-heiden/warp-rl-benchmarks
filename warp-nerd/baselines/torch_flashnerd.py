"""FlashNeRD (``ParallelNeRD``) in PyTorch: window forward (training) and streaming rollout with bounded KV caches.

Architecture (FlashNeRD, Sec. III-B/C; fixed-contact variant, contact terms folded into the inputs):

* ``h0 = W_e x_t + b_e``
* per block (span ``S``): ``z = RMSNorm(h)``, ``[q, k, v, g, r] = W_in z`` (one packed projection, ``H`` query heads,
  one 64-wide key/value head), ``a = MQA_S(q, k, v)`` with a learned bias per (head, lag) over the current frame and
  the ``S - 1`` previous ones, ``f = SiLU(g) * r``, ``h = h + W_out [a, f]`` (PaLM-style parallel block)
* readout ``p = W_h [RMSNorm(h_L), x_t] + b_h``, ``ds = W_o ReLU(p) + b_o + W_p x_t + b_p`` (``W_p``, ``b_p`` zero)

Streaming keeps, per block, a ring buffer of the last ``S`` key/value pairs per environment; slot ``step % S``
receives the new pair, the lag of slot ``j`` is ``(step - j) % S`` and a per-environment age masks slots from
before a reset. All indices live on the device, so a step is CUDA-graph capturable.

The optimized configuration follows the paper's settings: FP16 projections (autocast) with FP32 parameters,
residual stream, normalization and attention scores; ``torch.compile`` (``max-autotune`` optional) and one CUDA
graph per step.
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
from wnerd.config import FLASH, FlashConfig  # noqa: E402


STREAM_ATTN = {"impl": "elementwise"}  # "einsum" (batched GEMMs) or "elementwise" (fused by inductor)


class RMSNorm(nn.Module):
    def __init__(self, n, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n))

    def forward(self, x):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class FlashBlock(nn.Module):
    def __init__(self, cfg: FlashConfig, span: int):
        super().__init__()
        self.cfg, self.S = cfg, span
        C = cfg.hidden
        self.norm = RMSNorm(C, cfg.rms_eps)
        self.w_in = nn.Linear(C, cfg.packed, bias=False)
        self.w_out = nn.Linear(cfg.merged, C, bias=False)
        self.lag_bias = nn.Parameter(torch.zeros(cfg.n_head, span))

    def _split(self, P):
        c = self.cfg
        C, K, Fd = c.hidden, c.kv_dim, c.ffn
        return P.split([C, K, K, Fd, Fd], dim=-1)

    def window(self, h):
        """Training / reference: ``h`` (B, T, C) -> (B, T, C), every query sees its span of previous frames."""
        c = self.cfg
        B, T, _ = h.shape
        q, k, v, g, r = self._split(self.w_in(self.norm(h)))
        q = q.view(B, T, c.n_head, c.head_dim)
        s = torch.einsum("bthd,bsd->bhts", q.float(), k.float()) / math.sqrt(c.head_dim)
        t = torch.arange(T, device=h.device)
        lag = t[:, None] - t[None, :]
        valid = (lag >= 0) & (lag < self.S)
        s = s + self.lag_bias[:, lag.clamp(0, self.S - 1)]
        s = s.masked_fill(~valid, float("-inf"))
        p = torch.softmax(s, -1)
        a = torch.einsum("bhts,bsd->bthd", p, v.float()).reshape(B, T, c.hidden)
        f = F.silu(g) * r
        return h + self.w_out(torch.cat([a.to(f.dtype), f], -1))

    def stream(self, h, cache, step, age):
        """One frame: ``h`` (B, C); ``cache`` (B, S, 2 * K) ring buffer, ``step`` () and ``age`` (B,) int64."""
        c = self.cfg
        B = h.shape[0]
        q, k, v, g, r = self._split(self.w_in(self.norm(h)))
        slot = torch.remainder(step, self.S).view(1)
        cache.index_copy_(1, slot, torch.cat([k, v], -1).to(cache.dtype)[:, None])
        lag = torch.remainder(step - torch.arange(self.S, device=h.device), self.S)  # lag of each slot
        kc, vc = cache.split(c.kv_dim, -1)
        qh = q.view(B, c.n_head, 1, c.head_dim).float()
        if STREAM_ATTN["impl"] == "einsum":
            s = torch.einsum("bhd,bsd->bhs", qh[:, :, 0], kc.float()) / math.sqrt(c.head_dim)
        else:  # broadcast-multiply-reduce: inductor fuses the cast, scores, softmax and weighted sum
            s = (qh * kc[:, None].float()).sum(-1) / math.sqrt(c.head_dim)
        s = s + self.lag_bias[:, lag]
        s = s.masked_fill((lag[None, :] > age[:, None])[:, None, :], float("-inf"))
        p = torch.softmax(s, -1)
        if STREAM_ATTN["impl"] == "einsum":
            a = torch.einsum("bhs,bsd->bhd", p, vc.float()).reshape(B, c.hidden)
        else:
            a = (p[..., None] * vc[:, None].float()).sum(2).reshape(B, c.hidden)
        f = F.silu(g) * r
        return h + self.w_out(torch.cat([a.to(f.dtype), f], -1))


class FlashNeRD(nn.Module):
    def __init__(self, cfg: FlashConfig):
        super().__init__()
        self.cfg = cfg
        C = cfg.hidden
        self.embed = nn.Linear(cfg.d_in, C)
        self.blocks = nn.ModuleList([FlashBlock(cfg, s) for s in cfg.spans])
        self.norm_f = RMSNorm(C, cfg.rms_eps)
        self.w_h = nn.Linear(C + cfg.d_in, cfg.readout)
        self.w_o = nn.Linear(cfg.readout, cfg.d_out)
        self.w_p = nn.Linear(cfg.d_in, cfg.d_out)
        nn.init.zeros_(self.w_p.weight)
        nn.init.zeros_(self.w_p.bias)
        self.register_buffer("in_mean", torch.zeros(cfg.d_in))
        self.register_buffer("in_std", torch.ones(cfg.d_in))
        self.register_buffer("out_mean", torch.zeros(cfg.d_out))
        self.register_buffer("out_std", torch.ones(cfg.d_out))

    def readout(self, h, xn):
        p = self.w_h(torch.cat([self.norm_f(h).to(xn.dtype), xn], -1))
        return self.w_o(F.relu(p)) + self.w_p(xn)

    def forward(self, x):
        """Window forward (training): raw ``x`` (B, T, d_in) -> normalized increments (B, T, d_out)."""
        xn = (x - self.in_mean) / self.in_std
        h = self.embed(xn).float()
        for blk in self.blocks:
            h = blk.window(h)
        return self.readout(h, xn)

    def make_state(self, B, dtype=torch.float32):
        dev = self.in_mean.device
        caches = [torch.zeros(B, s, 2 * self.cfg.kv_dim, device=dev, dtype=dtype) for s in self.cfg.spans]
        return caches, torch.zeros((), dtype=torch.long, device=dev), torch.zeros(B, dtype=torch.long, device=dev)

    def step(self, x, caches, step, age):
        """Streaming rollout step: raw ``x`` (B, d_in) -> un-normalized increment (B, d_out); advances the state."""
        xn = (x - self.in_mean) / self.in_std
        h = self.embed(xn).float()
        for blk, cache in zip(self.blocks, caches):
            h = blk.stream(h, cache, step, age)
        out = self.readout(h, xn).float() * self.out_std + self.out_mean
        step.add_(1)
        age.add_(1)
        return out


def build(cfg: FlashConfig, seed=0, device="cuda", random_direct=False):
    torch.manual_seed(seed)
    m = FlashNeRD(cfg).to(device)
    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    with torch.no_grad():
        for blk in m.blocks:  # non-trivial lag biases and norm weights for the parity checks
            blk.lag_bias.copy_(torch.randn(blk.lag_bias.shape, generator=g) * 0.5)
            blk.norm.weight.copy_(1 + 0.1 * torch.randn(blk.norm.weight.shape, generator=g))
        if random_direct:
            m.w_p.weight.copy_(torch.randn(m.w_p.weight.shape, generator=g) * 0.05)
        m.in_mean.copy_(torch.randn(cfg.d_in, generator=g))
        m.in_std.copy_(torch.rand(cfg.d_in, generator=g) * 1.5 + 0.5)
        m.out_mean.copy_(torch.randn(cfg.d_out, generator=g))
        m.out_std.copy_(torch.rand(cfg.d_out, generator=g) * 1.5 + 0.5)
    return m


def export_weights(m):
    return {k: v.detach().float().cpu().numpy().copy() for k, v in m.state_dict().items()}


def timed(run, iters, repeats=5):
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--robot", default="cartpole", choices=list(FLASH))
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--mode", choices=["eager", "compile", "graph", "compile+graph"], default="compile+graph")
    p.add_argument("--compile-mode", default="default")
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    p.add_argument("--attn", choices=["einsum", "elementwise"], default="elementwise")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--json", default=None)
    a = p.parse_args()
    STREAM_ATTN["impl"] = a.attn

    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = FLASH[a.robot]
    m = build(cfg).eval()
    lowp = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(a.precision)
    caches, step, age = m.make_state(a.batch, dtype=lowp or torch.float32)
    x = torch.randn(a.batch, cfg.d_in, device="cuda")
    out = torch.empty(a.batch, cfg.d_out, device="cuda")

    def fn():
        with torch.no_grad(), torch.autocast("cuda", dtype=lowp or torch.float32, enabled=lowp is not None):
            out.copy_(m.step(x, caches, step, age))

    t0 = time.perf_counter()
    stepf = fn
    if "compile" in a.mode:
        stepf = torch.compile(fn, mode=None if a.compile_mode == "default" else a.compile_mode)
    if "graph" in a.mode:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                stepf()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            stepf()
        run = g.replay
    else:
        run = stepf
        for _ in range(3):
            run()
    torch.cuda.synchronize()
    setup = time.perf_counter() - t0
    for _ in range(10):
        run()
    ms, times = timed(run, a.iters)
    rec = {
        "framework": "torch",
        "model": "flashnerd",
        "task": "infer",
        "robot": a.robot,
        "batch": a.batch,
        "mode": a.mode + (f"[{a.compile_mode}]" if a.compile_mode != "default" and "compile" in a.mode else ""),
        "precision": a.precision,
        "attn": a.attn,
        "ms": ms,
        "times": times,
        "setup_s": setup,
        "transitions_per_s": a.batch / ms * 1e3,
    }
    print(json.dumps({k: v for k, v in rec.items() if k != "times"}))
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
