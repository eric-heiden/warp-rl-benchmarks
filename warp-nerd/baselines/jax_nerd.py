"""JAX NeRD models (transformer, MLP, LSTM) and their training / inference benchmarks.

A port of :mod:`torch_nerd` that computes exactly the same functions:

* ``gpt``: nanoGPT blocks (bias-free LayerNorm eps 1e-5, bias-free ``c_attn`` / ``c_proj`` / ``c_fc``, exact erf GELU,
  causal attention scaled by ``1/sqrt(D)``), ``wte`` with bias + learned position embedding rows ``[:T]``, ``ln_f``,
  ``lm_head`` without bias, head ``Linear(E, 64) -> ReLU -> Linear(64, d_out)``.
* ``mlp``: ReLU encoder ``[512, 256, 128]`` on the current step, then the head.
* ``lstm``: 2-layer LSTM (PyTorch gate order i, f, g, o) + the head. Training starts from a zero state; the input
  projection of each layer is hoisted out of the recurrence (one GEMM over all ``T * B`` rows) and ``lax.scan`` runs
  the recurrence. Inference is one rollout step with the state ``(h, c)``, each ``(L, B, H)``, carried (and donated).

Parameters are a flat ``{state_dict name: array}`` dict (the canonical names of :func:`torch_nerd.export_weights`);
``Linear`` / LSTM weights are stored transposed to ``(in, out)`` so every layer is ``x @ W``. The normalization
buffers (``in_mean`` ...) are a separate, non-trained dict.

Each training step / inference step is one ``jax.jit`` (parameters, optimizer state and LSTM state donated).

Precision:
* ``fp32``: float32 everywhere with TF32 matmuls (``jax_default_matmul_precision = "tensorfloat32"``), like
  ``torch.backends.cuda.matmul.allow_tf32 = True``.
* ``bf16``: mirrors ``torch.autocast(bfloat16)``: FP32 parameters, optimizer and loss; every matmul casts its inputs
  to bf16 and produces bf16 (FP32 accumulation); LayerNorm, softmax, the loss and the residual stream stay FP32;
  GELU / LSTM cell math are evaluated in FP32 on the bf16 matmul outputs.
* ``fp16``: the same with float16 (``torch.autocast(float16)``, no loss scaling, as in torch_nerd.py).

Attention (``--attn``): ``xla`` = explicit einsum / FP32 softmax / einsum (the analog of torch ``--attn math``; XLA
lowers it to batched Triton GEMMs + fusions), ``cudnn`` = ``jax.nn.dot_product_attention`` on cuDNN flash attention
(bf16 / fp16 only; the analog of torch ``sdpa``).
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # the GPU is shared: allocate on demand

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from jax import lax  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wnerd.config import NeRDConfig, nerd_config  # noqa: E402

F32 = jnp.float32
STATS = ("in_mean", "in_std", "out_mean", "out_std")
MODELS = ("gpt", "mlp", "lstm")

# ---------------------------------------------------------------------------------------------------------------------
# Weight exchange (canonical torch state_dict names; torch layout is (out, in), ours is (in, out))


def torch_shapes(kind: str, cfg: NeRDConfig) -> dict:
    """``{state_dict name: shape}`` of the torch module (torch layout)."""
    s = {k: (cfg.d_out if k.startswith("out") else cfg.d_in,) for k in STATS}
    if kind == "gpt":
        E = cfg.n_embd
        s.update({"wte.weight": (E, cfg.d_in), "wte.bias": (E,), "wpe.weight": (cfg.block_size, E)})
        for i in range(cfg.n_layer):
            s.update({
                f"h.{i}.ln_1.weight": (E,),
                f"h.{i}.attn.c_attn.weight": (3 * E, E),
                f"h.{i}.attn.c_proj.weight": (E, E),
                f"h.{i}.ln_2.weight": (E,),
                f"h.{i}.mlp.c_fc.weight": (4 * E, E),
                f"h.{i}.mlp.c_proj.weight": (E, 4 * E),
            })
        s.update({"ln_f.weight": (E,), "lm_head.weight": (E, E)})
        n_head_in = E
    elif kind == "mlp":
        sizes = [cfg.d_in, *cfg.mlp_sizes]
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            s.update({f"enc.{i}.weight": (b, a), f"enc.{i}.bias": (b,)})
        n_head_in = sizes[-1]
    elif kind == "lstm":
        H = cfg.lstm_hidden
        for l in range(cfg.lstm_layers):
            n_in = cfg.d_in if l == 0 else H
            s.update({
                f"lstm.weight_ih_l{l}": (4 * H, n_in),
                f"lstm.weight_hh_l{l}": (4 * H, H),
                f"lstm.bias_ih_l{l}": (4 * H,),
                f"lstm.bias_hh_l{l}": (4 * H,),
            })
        n_head_in = H
    else:
        raise ValueError(kind)
    s.update({
        "head.l1.weight": (cfg.head_hidden, n_head_in),
        "head.l1.bias": (cfg.head_hidden,),
        "head.l2.weight": (cfg.d_out, cfg.head_hidden),
        "head.l2.bias": (cfg.d_out,),
    })
    return s


def init_weights(kind: str, cfg: NeRDConfig, seed: int = 0) -> dict:
    """Random weights in torch layout with the distributions of ``torch_nerd.build`` (numpy RNG, not torch's)."""
    rng = np.random.default_rng(seed)
    shapes = torch_shapes(kind, cfg)
    w = {}
    for name, shape in shapes.items():
        if name in STATS:
            continue
        if kind == "lstm" and name.startswith("lstm."):  # nn.LSTM default: U(-1/sqrt(H), 1/sqrt(H))
            bound = 1.0 / math.sqrt(cfg.lstm_hidden)
            w[name] = rng.uniform(-bound, bound, shape)
        elif kind == "gpt" and not name.startswith("head."):  # nanoGPT initialization
            if len(shape) == 1 and name.endswith(".weight"):  # LayerNorm
                w[name] = np.ones(shape)
            elif name.endswith(".bias"):
                w[name] = np.zeros(shape)
            else:
                std = 0.02 / math.sqrt(2 * cfg.n_layer) if name.endswith("c_proj.weight") else 0.02
                w[name] = rng.normal(0.0, std, shape)
        else:  # nn.Linear default: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weight and bias
            bound = 1.0 / math.sqrt(shapes[name.rsplit(".", 1)[0] + ".weight"][1])
            w[name] = rng.uniform(-bound, bound, shape)
    w["in_mean"] = rng.standard_normal(cfg.d_in)
    w["in_std"] = rng.random(cfg.d_in) * 1.5 + 0.5
    w["out_mean"] = rng.standard_normal(cfg.d_out)
    w["out_std"] = rng.random(cfg.d_out) * 1.5 + 0.5
    return {k: np.asarray(v, np.float32) for k, v in w.items()}


def _transposed(name: str, ndim: int) -> bool:
    return ndim == 2 and name != "wpe.weight"  # Linear / LSTM weights; the embedding table keeps its layout


def import_weights(w: dict):
    """torch ``{name: ndarray}`` (``export_weights``) -> ``(params, stats)`` on the default device."""
    params, stats = {}, {}
    for k, v in w.items():
        v = np.asarray(v, np.float32)
        if k in STATS:
            stats[k] = jnp.asarray(v)
        else:
            params[k] = jnp.asarray(np.ascontiguousarray(v.T) if _transposed(k, v.ndim) else v)
    return params, stats


def export_weights(params: dict, stats: dict | None = None) -> dict:
    """Inverse of :func:`import_weights` (also maps gradient pytrees back to torch layout)."""
    out = {k: np.asarray(v, np.float32) for k, v in (stats or {}).items()}
    for k, v in params.items():
        v = np.asarray(v, np.float32)
        out[k] = np.ascontiguousarray(v.T) if _transposed(k, v.ndim) else v
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Layers


def mm(x, w, cdt):
    """``x @ w`` with inputs cast to the compute dtype; the output has the compute dtype (FP32 accumulation)."""
    return jnp.matmul(x.astype(cdt), w.astype(cdt))


def linear_w(x, w, b, cdt):
    return mm(x, w, cdt) + b.astype(cdt)


def linear(p, name, x, cdt):
    b = p.get(name + ".bias")
    return mm(x, p[name + ".weight"], cdt) if b is None else linear_w(x, p[name + ".weight"], b, cdt)


def layer_norm(x, w):
    """Bias-free LayerNorm in FP32 (autocast runs ``layer_norm`` in FP32)."""
    x = x.astype(F32)
    mu = jnp.mean(x, -1, keepdims=True)
    xc = x - mu
    var = jnp.mean(xc * xc, -1, keepdims=True)
    return xc * lax.rsqrt(var + 1e-5) * w


def gelu(x):
    """Exact (erf) GELU evaluated in FP32, rounded once to the input dtype (as PyTorch's bf16 GELU kernel)."""
    return jax.nn.gelu(x.astype(F32), approximate=False).astype(x.dtype)


def attention(q, k, v, causal: bool, impl: str = "xla"):
    """``q (B, Tq, H, D)``, ``k, v (B, Tk, H, D)`` -> ``(B, Tq, H, D)``; logits and softmax in FP32."""
    if impl == "cudnn":
        return jax.nn.dot_product_attention(q, k, v, is_causal=causal, implementation="cudnn")
    s = jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=F32) * (1.0 / math.sqrt(q.shape[-1]))
    if causal:
        s = jnp.where(jnp.tril(jnp.ones(s.shape[-2:], bool)), s, -jnp.inf)
    pr = jax.nn.softmax(s, axis=-1).astype(v.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", pr, v)


def lstm_cell(g, c):
    """PyTorch gate order ``i, f, g, o``; ``g (B, 4H)`` and ``c`` in FP32."""
    i, f, gg, o = jnp.split(g, 4, axis=-1)
    c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(gg)
    return jax.nn.sigmoid(o) * jnp.tanh(c), c


# ---------------------------------------------------------------------------------------------------------------------
# Models


class NeRD:
    """Pure functions of ``(params, stats, inputs)`` for one model kind / precision (closed over by ``jax.jit``)."""

    def __init__(self, kind: str, cfg: NeRDConfig, precision: str = "fp32", attn: str = "xla", unroll=True):
        assert kind in MODELS, kind
        if attn == "cudnn" and precision == "fp32":
            raise ValueError("cuDNN attention needs bf16 or fp16")
        self.kind, self.cfg, self.precision, self.attn, self.unroll = kind, cfg, precision, attn, unroll
        self.cdt = {"bf16": jnp.bfloat16, "fp16": jnp.float16}.get(precision, F32)  # matmul compute dtype

    # -- shared pieces
    @staticmethod
    def normalize(s, x):
        return (x - s["in_mean"]) / s["in_std"]

    @staticmethod
    def unnormalize(s, y):
        return y.astype(F32) * s["out_std"] + s["out_mean"]

    def head(self, p, h):
        return linear(p, "head.l2", jax.nn.relu(linear(p, "head.l1", h, self.cdt)), self.cdt)

    # -- forward passes: raw inputs -> normalized predictions (compute dtype)
    def forward(self, p, s, x, last_only=False):
        """``gpt`` / ``lstm``: ``(B, T, d_in) -> (B, T, d_out)`` (``(B, 1, d_out)`` if last_only); ``mlp``: rows."""
        return getattr(self, "_" + self.kind)(p, s, x, last_only)

    def _gpt(self, p, s, x, last_only):
        cfg, cdt = self.cfg, self.cdt
        B, T, _ = x.shape
        E, H = cfg.n_embd, cfg.n_head
        D = E // H
        h = linear(p, "wte", self.normalize(s, x), cdt) + p["wpe.weight"][:T]  # FP32 residual stream
        for i in range(cfg.n_layer):
            pre = f"h.{i}."
            lo = last_only and i == cfg.n_layer - 1  # last block: only the last query (no mask needed)
            qkv = linear(p, pre + "attn.c_attn", layer_norm(h, p[pre + "ln_1.weight"]), cdt)
            q, k, v = (t.reshape(B, T, H, D) for t in jnp.split(qkv, 3, axis=-1))
            if lo:
                q, h = q[:, -1:], h[:, -1:]
            a = attention(q, k, v, causal=not lo, impl=self.attn)
            h = h + linear(p, pre + "attn.c_proj", a.reshape(B, -1, E), cdt)
            m = gelu(linear(p, pre + "mlp.c_fc", layer_norm(h, p[pre + "ln_2.weight"]), cdt))
            h = h + linear(p, pre + "mlp.c_proj", m, cdt)
        return self.head(p, linear(p, "lm_head", layer_norm(h, p["ln_f.weight"]), cdt))

    def _mlp(self, p, s, x, last_only=False):
        h = self.normalize(s, x)
        for i in range(len(self.cfg.mlp_sizes)):
            h = jax.nn.relu(linear(p, f"enc.{i}", h, self.cdt))
        return self.head(p, h)

    def _lstm(self, p, s, x, last_only=False):
        """Training forward from a zero state, time-major inside: ``(B, T, d_in) -> (B, T, d_out)``."""
        cdt = self.cdt
        B = x.shape[0]
        Hd = self.cfg.lstm_hidden
        seq = jnp.swapaxes(self.normalize(s, x), 0, 1)  # (T, B, d_in)
        for l in range(self.cfg.lstm_layers):
            b = (p[f"lstm.bias_ih_l{l}"] + p[f"lstm.bias_hh_l{l}"]).astype(cdt)
            xg = mm(seq, p[f"lstm.weight_ih_l{l}"], cdt) + b  # hoisted input projection: one (T*B, 4H) GEMM
            w_hh = p[f"lstm.weight_hh_l{l}"].astype(cdt)

            def step(carry, xg_t, w_hh=w_hh):
                h, c = carry
                h, c = lstm_cell(xg_t.astype(F32) + mm(h, w_hh, cdt).astype(F32), c)
                h = h.astype(cdt)  # only consumed by matmuls
                return (h, c), h

            init = (jnp.zeros((B, Hd), cdt), jnp.zeros((B, Hd), F32))
            _, seq = lax.scan(step, init, xg, unroll=self.unroll)  # (T, B, H)
        return jnp.swapaxes(self.head(p, seq), 0, 1)

    # -- training
    def loss(self, p, s, x, y):
        return jnp.mean(jnp.square(self.forward(p, s, x).astype(F32) - y))

    def train_step(self, lr=1e-3):
        """``(tx, step)``; ``step(params, opt_state, loss_sum, stats, x, y)`` with the first three donated."""
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr, b1=0.9, b2=0.999, eps=1e-8))

        @functools.partial(jax.jit, donate_argnums=(0, 1, 2))
        def step(params, opt_state, loss_sum, stats, x, y):
            loss, grads = jax.value_and_grad(self.loss)(params, stats, x, y)
            updates, opt_state = tx.update(grads, opt_state, params)
            return optax.apply_updates(params, updates), opt_state, loss_sum + loss

        return tx, step

    # -- inference
    def predict(self, p, s, x, last_only=False):
        """One rollout step: un-normalized prediction ``(B, d_out)`` (gpt: last step of each window)."""
        y = self.forward(p, s, x, last_only)
        return self.unnormalize(s, y[:, -1] if self.kind == "gpt" else y)

    def lstm_step(self, p, s, x, state):
        """Faithful rollout step (two GEMMs and both biases per layer, as ``nn.LSTM``): ``-> (y, (h, c))``."""
        h, c = state
        inp, hs, cs = self.normalize(s, x), [], []
        for l in range(self.cfg.lstm_layers):
            g = (linear_w(inp, p[f"lstm.weight_ih_l{l}"], p[f"lstm.bias_ih_l{l}"], self.cdt).astype(F32)
                 + linear_w(h[l], p[f"lstm.weight_hh_l{l}"], p[f"lstm.bias_hh_l{l}"], self.cdt).astype(F32))
            inp, cl = lstm_cell(g, c[l])
            hs.append(inp)
            cs.append(cl)
        return self.unnormalize(s, self.head(p, inp)), (jnp.stack(hs), jnp.stack(cs))

    def lstm_fused_weights(self, p):
        """Per layer ``[W_ih; W_hh]`` ``(in + H, 4H)`` and ``b_ih + b_hh`` (computed once, outside the step)."""
        L = self.cfg.lstm_layers
        ws = [jnp.concatenate([p[f"lstm.weight_ih_l{l}"], p[f"lstm.weight_hh_l{l}"]], 0) for l in range(L)]
        bs = [p[f"lstm.bias_ih_l{l}"] + p[f"lstm.bias_hh_l{l}"] for l in range(L)]
        return {"ws": ws, "bs": bs, "head": {k: v for k, v in p.items() if k.startswith("head.")}}

    def lstm_step_fused(self, fp, s, x, state):
        """Optimized rollout step: one GEMM per layer on ``[x, h]``: ``-> (y, (h, c))``."""
        h, c = state
        inp, hs, cs = self.normalize(s, x), [], []
        for l, (w, b) in enumerate(zip(fp["ws"], fp["bs"])):
            g = linear_w(jnp.concatenate([inp, h[l]], -1), w, b, self.cdt).astype(F32)
            inp, cl = lstm_cell(g, c[l])
            hs.append(inp)
            cs.append(cl)
        return self.unnormalize(s, self.head(fp["head"], inp)), (jnp.stack(hs), jnp.stack(cs))


# ---------------------------------------------------------------------------------------------------------------------
# Benchmark


def make_data(kind, cfg, B, seed=0, train=True):
    """Same shapes and distribution as ``torch_nerd.make_data`` (numpy RNG)."""
    rng = np.random.default_rng(seed + 7)
    if kind == "mlp" and not train:
        shape = (B, cfg.d_in)
    elif kind == "mlp":
        shape = (B * cfg.T, cfg.d_in)  # same number of transitions as the windows
    else:
        shape = (B, cfg.T, cfg.d_in)
    x = rng.standard_normal(shape, dtype=np.float32) * 1.3 + 0.2
    y = rng.standard_normal((*shape[:-1], cfg.d_out), dtype=np.float32)
    return jnp.asarray(x), jnp.asarray(y)


def group_ms(run, n):
    """Wall-clock ms per call of ``n`` back-to-back (asynchronously dispatched) calls, blocking at the end."""
    t = time.perf_counter()
    for _ in range(n):
        out = run()
    jax.block_until_ready(out)
    return (time.perf_counter() - t) / n * 1e3


def warm_up(run, iters, t_ready, warmup_s, max_s, window=3, tol=0.05):
    """Run groups of ``iters`` calls until ``warmup_s`` passed since compilation AND the last ``window`` groups agree
    within ``tol`` (JAX runs 10-60x slow for ~75 s after compiling on this machine); give up on stability at
    ``max_s``."""
    hist = []
    while True:
        hist.append(group_ms(run, iters))
        el = time.perf_counter() - t_ready
        last = hist[-window:]
        stable = len(last) == window and max(last) <= (1 + tol) * min(last)
        if el >= warmup_s and stable:
            break
        if el >= max_s:
            print(f"warning: timings not stable after {el:.0f} s of warm-up", file=sys.stderr)
            break
    print(f"warm-up {el:.0f} s, {len(hist)} groups, last ms/call {[round(t, 4) for t in last]}", file=sys.stderr)
    return el


def timed(run, iters, repeats=5):
    """Median ms per call over ``repeats`` groups of ``iters`` calls."""
    times = [group_ms(run, iters) for _ in range(repeats)]
    return float(np.median(times)), times


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), default="gpt")
    p.add_argument("--task", choices=["train", "infer"], default="train")
    p.add_argument("--robot", default="ant")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--opt", action="store_true", help="inference optimizations (last-step-only, fused LSTM cell)")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--json", default=None)
    p.add_argument("--weights", default=None, help=".npz of torch_nerd.export_weights (default: random init)")
    p.add_argument("--warmup-s", type=float, default=90.0, help="minimum warm-up after compilation (s)")
    p.add_argument("--warmup-max-s", type=float, default=None, help="stop waiting for stable timings (default 2x+30)")
    p.add_argument("--attn", choices=["xla", "cudnn"], default="xla",
                   help="gpt attention: XLA einsums (~torch math) or cuDNN flash attention (~torch sdpa; bf16/fp16)")
    p.add_argument("--lstm-unroll", type=int, default=0, help="lax.scan unroll of the LSTM recurrence (0 = full)")
    a = p.parse_args()

    jax.config.update("jax_default_matmul_precision", "tensorfloat32")  # fp32 matmuls on TF32 (torch allow_tf32)
    cfg = nerd_config(a.robot)
    model = NeRD(a.model, cfg, a.precision, a.attn, unroll=a.lstm_unroll or True)
    w = dict(np.load(a.weights)) if a.weights else init_weights(a.model, cfg, seed=0)
    params, stats = import_weights(w)
    x, y = make_data(a.model, cfg, a.batch, train=a.task == "train")

    if a.task == "train":
        tx, step = model.train_step()
        st = [params, tx.init(params), jnp.zeros((), F32)]

        def run():
            st[:] = step(*st, stats, x, y)
            return st
    elif a.model == "lstm":
        L, Hd = cfg.lstm_layers, cfg.lstm_hidden
        xs = x[:, 0]
        st = [(jnp.zeros((L, a.batch, Hd), F32), jnp.zeros((L, a.batch, Hd), F32))]
        if a.opt:
            weights = jax.block_until_ready(jax.jit(model.lstm_fused_weights)(params))
            fn = jax.jit(model.lstm_step_fused, donate_argnums=3)
        else:
            weights, fn = params, jax.jit(model.lstm_step, donate_argnums=3)

        def run():
            out, st[0] = fn(weights, stats, xs, st[0])
            return out, st[0]
    else:
        fn = jax.jit(functools.partial(model.predict, last_only=a.opt))

        def run():
            return fn(params, stats, x)

    t0 = time.perf_counter()
    jax.block_until_ready(run())  # trace, compile (incl. autotuning) and run once
    t_ready = time.perf_counter()
    setup = t_ready - t0
    max_s = a.warmup_max_s if a.warmup_max_s is not None else 2 * a.warmup_s + 30
    warm_up(run, a.iters, t_ready, a.warmup_s, max_s)
    ms, times = timed(run, a.iters)
    rows = a.batch * (cfg.T if a.task == "train" else 1)
    mode = "jit" + (f"[unroll={a.lstm_unroll}]" if a.lstm_unroll and a.model == "lstm" and a.task == "train" else "")
    rec = {
        "framework": "jax",
        "model": a.model,
        "task": a.task,
        "robot": a.robot,
        "batch": a.batch,
        "mode": mode,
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
