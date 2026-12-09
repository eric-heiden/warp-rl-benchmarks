"""Parity check of ``baselines/jax_nerd.py`` against ``baselines/torch_nerd.py`` (FP32, no TF32).

PyTorch and JAX live in different Python environments, so the check runs in two stages that exchange one ``.npz``
per model (weights in torch layout, inputs, outputs, loss, gradients, parameters after one training step):

    $TORCH_PY bench/check_jax.py torch     # the PyTorch environment (mujoco_playground/.venv)
    XLA_PYTHON_CLIENT_PREALLOCATE=false $JAX_PY bench/check_jax.py jax     # the JAX environment

The torch stage disables TF32 (matmuls and cuDNN); the JAX stage uses ``jax_default_matmul_precision = highest``.
Relative errors are ``max |jax - torch| / max |torch|`` per tensor. bf16 / fp16 comparisons (torch autocast vs the
JAX mixed-precision policy) are printed for information; they differ by low-precision rounding (~1e-2 / ~1e-3).
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wnerd.config import nerd_config  # noqa: E402

DEFAULT_DIR = os.path.join(tempfile.gettempdir(), "jaxcheck")
MODELS = ("gpt", "mlp", "lstm")
LR = 1e-3


def torch_stage(out_dir, B, robot):
    import torch
    import torch.nn.functional as F

    from baselines import torch_nerd as tn

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False  # nn.LSTM runs on cuDNN
    torch.set_float32_matmul_precision("highest")
    cfg, dev = nerd_config(robot), "cuda"
    os.makedirs(out_dir, exist_ok=True)
    for kind in MODELS:
        m = tn.build(kind, cfg, seed=0, device=dev)
        g = torch.Generator().manual_seed(123)
        with torch.no_grad():  # perturb constant-initialized parameters (LayerNorm 1, biases 0) so each one matters
            for p in m.parameters():
                if bool((p == p.flatten()[0]).all()):
                    p.add_(0.1 * torch.randn(p.shape, generator=g).to(dev))
        w = tn.export_weights(m)
        rows = (B * cfg.T,) if kind == "mlp" else (B, cfg.T)
        x = (torch.randn(*rows, cfg.d_in, generator=g) * 1.3 + 0.2).to(dev)
        y = torch.randn(*rows, cfg.d_out, generator=g).to(dev)
        xs = (torch.randn(B, cfg.d_in, generator=g) * 1.3 + 0.2).to(dev)  # one rollout step (mlp, lstm)
        r = {"x": x, "y": y, "xs": xs}
        if kind == "lstm":
            L, H = cfg.lstm_layers, cfg.lstm_hidden
            r["h0"] = (0.5 * torch.randn(L, B, H, generator=g)).to(dev)
            r["c0"] = torch.randn(L, B, H, generator=g).to(dev)
        with torch.no_grad():
            for prefix, lowp in (("", None), ("bf16/", torch.bfloat16), ("fp16/", torch.float16)):
                with torch.autocast("cuda", dtype=lowp or torch.bfloat16, enabled=lowp is not None):
                    r[prefix + "fwd"] = m(x).float()
                    if kind == "gpt":
                        r[prefix + "pred"] = m.predict(x)
                        r[prefix + "pred_last"] = m.predict(x, last_only=True)
                    elif kind == "mlp":
                        r[prefix + "pred"] = m.predict(xs)
                    else:
                        h, c = r["h0"].clone(), r["c0"].clone()
                        r[prefix + "step_y"] = m.step(xs, h, c)
                        r[prefix + "step_h"], r[prefix + "step_c"] = h, c
                        ws, bs = m.fused_weights()
                        h, c = r["h0"].clone(), r["c0"].clone()
                        r[prefix + "fused_y"] = m.step_fused(xs, h, c, ws, bs)
                        r[prefix + "fused_h"], r[prefix + "fused_c"] = h, c
        loss = F.mse_loss(m(x).float(), y)
        loss.backward()
        r["loss"] = loss
        r.update({f"g/{k}": p.grad for k, p in m.named_parameters()})
        m2 = tn.build(kind, cfg, seed=0, device=dev)  # one training step (clip + Adam) from the same weights
        tn.import_weights(m2, w)
        tn.Trainer(m2).step(x, y)
        r.update({f"s/{k}": v for k, v in tn.export_weights(m2).items()})
        r.update({f"w/{k}": v for k, v in w.items()})
        out = {k: v.detach().float().cpu().numpy() if torch.is_tensor(v) else np.asarray(v) for k, v in r.items()}
        path = os.path.join(out_dir, f"{kind}.npz")
        np.savez(path, **out)
        print(f"{kind}: wrote {path} (loss {loss.item():.6f})")


def jax_stage(in_dir, robot):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp

    from baselines import jax_nerd as jn

    jax.config.update("jax_default_matmul_precision", "highest")
    cfg = nerd_config(robot)

    def rel(a, b):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        assert a.shape == b.shape, (a.shape, b.shape)
        d = np.abs(a - b).max()
        return d, d / max(np.abs(b).max(), 1e-30)

    def report(name, a, b, tol):
        d, r = rel(a, b)
        print(f"  {name:30s} max abs {d:.2e}  rel {r:.2e}  {'ok' if r <= tol else 'CHECK'}")
        return r

    worst_all = 0.0
    for kind in MODELS:
        d = np.load(os.path.join(in_dir, f"{kind}.npz"))
        w = {k[2:]: d[k] for k in d.files if k.startswith("w/")}
        params, stats = jn.import_weights(w)
        x, y, xs = (jnp.asarray(d[k]) for k in ("x", "y", "xs"))
        worst = []
        for prec, tol in (("fp32", 1e-4), ("bf16", 5e-2), ("fp16", 1e-2)):
            m = jn.NeRD(kind, cfg, prec)
            pre = "" if prec == "fp32" else prec + "/"
            print(f"{kind} [{prec}{', informational' if prec != 'fp32' else ''}]")
            res = [report("forward (normalized, window)", jax.jit(m.forward)(params, stats, x), d[pre + "fwd"], tol)]
            if kind == "gpt":
                for name, lo in (("pred", False), ("pred_last", True)):
                    out = jax.jit(functools.partial(m.predict, last_only=lo))(params, stats, x)
                    res.append(report(f"predict (last_only={lo})", out, d[pre + name], tol))
                if prec != "fp32":
                    mc = jn.NeRD(kind, cfg, prec, attn="cudnn")
                    out = jax.jit(functools.partial(mc.predict, last_only=True))(params, stats, x)
                    report("predict (last_only, cuDNN attn)", out, d[pre + "pred_last"], tol)
            elif kind == "mlp":
                res.append(report("predict", jax.jit(m.predict)(params, stats, xs), d[pre + "pred"], tol))
            else:
                state = (jnp.asarray(d["h0"]), jnp.asarray(d["c0"]))
                steps = (("step", m.lstm_step, params), ("fused", m.lstm_step_fused, m.lstm_fused_weights(params)))
                for name, fn, wts in steps:
                    out, (h, c) = jax.jit(fn)(wts, stats, xs, state)
                    for k, v in (("y", out), ("h", h), ("c", c)):
                        res.append(report(f"{name} {k}", v, d[f"{pre}{name}_{k}"], tol))
            if prec == "fp32":
                worst += res

        m = jn.NeRD(kind, cfg, "fp32")
        loss, grads = jax.jit(jax.value_and_grad(m.loss))(params, stats, x, y)
        worst.append(report("loss", loss, d["loss"], 1e-4))
        gt = jn.export_weights(grads)
        assert set(gt) == {k[2:] for k in d.files if k.startswith("g/")}
        g_rel = sorted(((rel(gt[k], d["g/" + k])[1], k) for k in gt), reverse=True)
        print(f"  gradients ({len(gt)} tensors): worst rel {g_rel[0][0]:.2e} ({g_rel[0][1]}), "
              f"median {g_rel[len(g_rel) // 2][0]:.2e}  {'ok' if g_rel[0][0] <= 1e-4 else 'CHECK'}")
        worst.append(g_rel[0][0])

        tx, step = m.train_step(LR)
        p0 = jax.tree.map(jnp.copy, params)
        p1, _, loss_sum = step(p0, tx.init(p0), jnp.zeros((), jnp.float32), stats, x, y)
        p1 = jn.export_weights(p1)
        dp = max(np.abs(p1[k] - d["s/" + k]).max() for k in p1)
        print(f"  one train step (clip + Adam): max |p_jax - p_torch| = {dp:.2e} = {dp / LR:.2e} lr, "
              f"loss {float(loss_sum):.6f} vs {float(d['loss']):.6f}")
        print(f"  => {kind}: worst fp32 relative error {max(worst):.2e}")
        worst_all = max(worst_all, max(worst))
    print(f"overall worst fp32 relative error {worst_all:.2e}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["torch", "jax"])
    p.add_argument("--dir", default=DEFAULT_DIR)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--robot", default="ant")
    a = p.parse_args()
    if a.stage == "torch":
        torch_stage(a.dir, a.batch, a.robot)
    else:
        jax_stage(a.dir, a.robot)


if __name__ == "__main__":
    main()
