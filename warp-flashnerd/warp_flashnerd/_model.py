# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""FlashNeRD in Warp: parameters, rolling inference step and training step, each replayed from one CUDA graph."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import warp as wp
from newton_neural.backbones import BackboneFlash
from newton_neural.models import FlashNeRD

from warp_nn import linalg

from . import _fast as F
from . import _kernels as K

_DTYPES = {"fp32": wp.float32, "fp16": wp.float16, "bf16": wp.bfloat16}
_PAD = 64  # parameters start at multiples of 64 elements (256 bytes in FP32), as cuBLASLt operands prefer
_NEWTON_SCHULZ = (3.4445, -4.7750, 2.0315)  # Muon's quintic iteration, as newton-neural's OptimizerMuon
FEATURE_LIMIT = 10.0  # normalized features are clamped to this many standard deviations, as FlashNeRD.inputs


def _pad8(n: int) -> int:
    return (n + 7) // 8 * 8


@dataclass
class _Param:
    name: str
    shape: tuple[int, ...]
    group: str  # "atomic" (gradient accumulated with atomics), "adam" or "muon"
    offset: int = 0
    true_shape: tuple[int, ...] = ()  # the unpadded matrix, for Muon's step size

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))


@dataclass
class FlashConfig:
    """The geometry of a FlashNeRD network of newton-neural (:class:`FlashNeRDNetwork` with a
    :class:`~newton_neural.backbones.BackboneFlash`)."""

    features: int
    outputs: int
    heads: int
    head_dim: int
    ffn: int
    spans: tuple[int, ...]
    head_hidden: int
    eps: float = 1e-6
    shapes: list[K.Shape] = field(default_factory=list)

    @property
    def width(self) -> int:
        return self.heads * self.head_dim

    @property
    def receptive_field(self) -> int:
        return 1 + sum(s - 1 for s in self.spans)

    @staticmethod
    def from_network(network) -> FlashConfig:
        backbone = network.backbone
        if not isinstance(backbone, BackboneFlash):
            raise TypeError(f"the Warp FlashNeRD runs the BackboneFlash backbone, got {type(backbone).__name__}")
        if network.injection is not None:
            raise NotImplementedError("the Warp FlashNeRD does not run contact injection (a model with contact_input)")
        norms = [network.norm, *(block.norm for block in backbone.blocks)]
        eps = {torch.finfo(torch.float32).eps if n.eps is None else float(n.eps) for n in norms}
        if len(eps) != 1:
            raise ValueError(f"the RMSNorm layers of the network have different epsilons {sorted(eps)}")
        cfg = FlashConfig(
            features=network.embed.in_features,
            outputs=network.readout_out.out_features,
            heads=backbone.head_count,
            head_dim=backbone.head_dim,
            ffn=backbone.ffn_dim,
            spans=tuple(int(s) for s in backbone.spans),
            head_hidden=network.readout_hidden.out_features,
            eps=eps.pop(),
        )
        cfg.shapes = [K.Shape(cfg.heads, cfg.head_dim, cfg.ffn, s) for s in cfg.spans]
        return cfg


class WarpFlashNeRD:
    """A :class:`~newton_neural.models.FlashNeRD` of newton-neural run with Warp.

    Holds the network's parameters in one flat FP32 buffer, transposed to ``[in, out]`` so that every linear layer,
    forward and backward, is one :func:`warp_nn.linalg.gemm` and weight gradients get the bias gradient fused in. With
    ``dtype`` ``"bf16"`` or ``"fp16"``, a low-precision copy of the parameters feeds the GEMMs, which accumulate in
    FP32, and the GEMMs' activations are stored in that precision, as under ``torch.autocast`` in newton-neural; the
    residual stream, norms, attention scores and the ring of keys and values, the outputs, the loss and the optimizer
    stay in FP32. Feature extraction, contact inputs and integration stay with the model's system in PyTorch: the
    Warp model takes the system's features and returns (or trains) the network's denormalized predictions.

    Args:
        nerd: The model (its ``network``, ``feature_normalizer`` and ``output_normalizer``). Contact injection is not
            supported.
        dtype: ``"fp32"``, ``"bf16"`` or ``"fp16"``.
        tf32: Allow TF32 tensor cores for FP32 GEMMs.
        vectorize: Use the vectorized row kernels where the shapes allow (heads of a multiple of 64 features).
        device: A Warp CUDA device.
    """

    def __init__(
        self,
        nerd: FlashNeRD,
        *,
        dtype: str = "bf16",
        tf32: bool = False,
        vectorize: bool = True,
        device: str | None = None,
    ) -> None:
        self.cfg = cfg = FlashConfig.from_network(nerd.network)
        self.device = wp.get_device(device or "cuda:0")
        self.dtype_name = dtype
        self.AT = _DTYPES[dtype]
        self.lowp = self.AT != wp.float32
        self.tf32 = tf32
        self.vectorize = vectorize
        self.split_swiglu = False  # True: SwiGLU in its own elementwise kernels (slower: it rereads the projection)
        self.split_swiglu_step = True  # the rolling step: a warp per world and head, SwiGLU in its own kernel
        self.NFP, self.NOP = _pad8(cfg.features), _pad8(cfg.outputs)
        C, R, NFP, NOP = cfg.width, cfg.head_hidden, self.NFP, self.NOP
        L = len(cfg.spans)
        specs = []
        for i in range(L):  # gradients accumulated by column-sum kernels: zeroed once per step
            specs.append(_Param(f"norm{i}", (C,), "atomic"))
            specs.append(_Param(f"bias{i}", (cfg.heads * cfg.spans[i],), "atomic"))
        specs.append(_Param("norm", (C,), "atomic"))
        specs += [
            _Param("W_e", (NFP, C), "adam"),
            _Param("b_e", (C,), "adam"),
            _Param("b_h", (R,), "adam"),
            _Param("W_od", (R + NFP, NOP), "adam"),  # [readout_out; direct]
            _Param("b_o", (NOP,), "adam"),
            _Param("b_d", (NOP,), "adam"),
        ]
        # Muon's matrices (the network's hidden_weights()) last, each group contiguous so that it is one batched array
        specs += [
            _Param(f"W_in{i}", (C, cfg.shapes[i].packed), "muon", true_shape=(C, cfg.shapes[i].packed))
            for i in range(L)
        ]
        specs += [
            _Param(f"W_out{i}", (cfg.shapes[i].merged, C), "muon", true_shape=(cfg.shapes[i].merged, C))
            for i in range(L)
        ]
        specs.append(_Param("W_h", (C + NFP, R), "muon", true_shape=(C + cfg.features, R)))
        offset = 0
        for p in specs:
            p.offset = offset
            offset += (p.size + _PAD - 1) // _PAD * _PAD
        self.specs = {p.name: p for p in specs}
        self.count = offset
        self.atomic_end = max(p.offset + p.size for p in specs if p.group == "atomic")
        self.adam_end = min(p.offset for p in specs if p.group == "muon")
        dev = self.device
        self.p = wp.zeros(offset, dtype=float, device=dev)
        self.p16 = wp.zeros(offset, dtype=self.AT, device=dev) if self.lowp else self.p
        self.P = {n: self._view(self.p, s) for n, s in self.specs.items()}
        self.P16 = {n: self._view(self.p16, s) for n, s in self.specs.items()}
        self._dummy = wp.zeros(1, dtype=float, device=dev)
        self.b_sum = wp.zeros(NOP, dtype=float, device=dev)  # readout_out.bias + direct.bias
        self.in_mean = wp.zeros(cfg.features, dtype=float, device=dev)
        self.in_std = wp.ones(cfg.features, dtype=float, device=dev)
        self.out_mean = wp.zeros(cfg.outputs, dtype=float, device=dev)
        self.out_std = wp.ones(cfg.outputs, dtype=float, device=dev)
        self.load(nerd)

    def _view(self, base: wp.array, spec: _Param) -> wp.array:
        size = wp.types.type_size_in_bytes(base.dtype)
        return wp.array(ptr=base.ptr + size * spec.offset, shape=spec.shape, dtype=base.dtype, device=self.device)

    # -- parameters ------------------------------------------------------------------------------------------------

    def load(self, nerd: FlashNeRD) -> None:
        """Copy the network's parameters and the model's feature and output normalization from ``nerd``."""
        net = nerd.network
        cfg, C, nf = self.cfg, self.cfg.width, self.cfg.features
        flat = np.zeros(self.count, np.float32)

        def put(name: str, value: np.ndarray) -> None:
            s = self.specs[name]
            block = np.zeros(s.shape, np.float32)
            block[tuple(slice(0, d) for d in value.shape)] = value
            flat[s.offset : s.offset + s.size] = block.ravel()

        def t(x: torch.Tensor) -> np.ndarray:
            return x.detach().float().cpu().numpy()

        put("W_e", t(net.embed.weight).T)
        put("b_e", t(net.embed.bias))
        for i, blk in enumerate(net.backbone.blocks):
            put(f"norm{i}", t(blk.norm.weight))
            put(f"bias{i}", t(blk.attention.lag_bias).ravel())
            put(f"W_in{i}", t(blk.inp.weight).T)
            put(f"W_out{i}", t(blk.out.weight).T)
        put("norm", t(net.norm.weight))
        hidden = t(net.readout_hidden.weight)  # [R, C + nf]
        W_h = np.zeros((C + self.NFP, cfg.head_hidden), np.float32)
        W_h[: C + nf] = hidden.T
        put("W_h", W_h)
        put("b_h", t(net.readout_hidden.bias))
        W_od = np.zeros((cfg.head_hidden + self.NFP, self.NOP), np.float32)
        W_od[: cfg.head_hidden, : cfg.outputs] = t(net.readout_out.weight).T
        W_od[cfg.head_hidden : cfg.head_hidden + nf, : cfg.outputs] = t(net.direct.weight).T
        put("W_od", W_od)
        put("b_o", t(net.readout_out.bias))
        put("b_d", t(net.direct.bias))
        self.p.assign(flat)
        self.refresh()
        self.in_mean.assign(t(nerd.feature_normalizer.mean))
        self.in_std.assign(t(nerd.feature_normalizer.std))
        self.out_mean.assign(t(nerd.output_normalizer.mean))
        self.out_std.assign(t(nerd.output_normalizer.std))

    def unpack(self, flat: wp.array | np.ndarray | None = None) -> dict[str, np.ndarray]:
        """A flat buffer laid out as the parameters (by default the parameters, or e.g. their gradients) as arrays
        named and shaped as ``nerd.network.named_parameters()``."""
        C, nf, R, no = self.cfg.width, self.cfg.features, self.cfg.head_hidden, self.cfg.outputs
        flat = self.p.numpy() if flat is None else (flat.numpy() if isinstance(flat, wp.array) else flat)

        def get(name: str) -> np.ndarray:
            s = self.specs[name]
            return flat[s.offset : s.offset + s.size].reshape(s.shape)

        out = {"embed.weight": get("W_e")[:nf].T, "embed.bias": get("b_e")}
        for i, S in enumerate(self.cfg.spans):
            out[f"backbone.blocks.{i}.attention.lag_bias"] = get(f"bias{i}").reshape(self.cfg.heads, S)
            out[f"backbone.blocks.{i}.norm.weight"] = get(f"norm{i}")
            out[f"backbone.blocks.{i}.inp.weight"] = get(f"W_in{i}").T
            out[f"backbone.blocks.{i}.out.weight"] = get(f"W_out{i}").T
        out["norm.weight"] = get("norm")
        out["readout_hidden.weight"] = get("W_h")[: C + nf].T
        out["readout_hidden.bias"] = get("b_h")
        W_od = get("W_od")
        out["readout_out.weight"] = W_od[:R, :no].T
        out["readout_out.bias"] = get("b_o")[:no]
        out["direct.weight"] = W_od[R : R + nf, :no].T
        out["direct.bias"] = get("b_d")[:no]
        return {k: np.ascontiguousarray(v) for k, v in out.items()}

    def store(self, nerd: FlashNeRD) -> None:
        """Copy the parameters back into the network of ``nerd``."""
        values = self.unpack()
        with torch.no_grad():
            for name, param in nerd.network.named_parameters():
                param.copy_(torch.from_numpy(values[name]).to(param))

    def refresh(self) -> None:
        """Update the low-precision copy and the summed readout bias after the FP32 parameters changed."""
        if self.lowp:
            wp.launch(K.cast_range, dim=self.count, inputs=[self.p, self.p16, 0], device=self.device)
        wp.launch(K.add_vectors, dim=self.NOP, inputs=[self.P["b_o"], self.P["b_d"], self.b_sum], device=self.device)

    # -- shared pieces ---------------------------------------------------------------------------------------------

    def _gemm(self, a, b, out, **kw) -> None:
        linalg.gemm(a, b, out, tf32=self.tf32, record_tape=False, **kw)

    def _rows(self, kernel, rows: int, inputs: list) -> None:
        # one warp per row (lanes along the second dimension), several rows per block for occupancy
        wp.launch(kernel, dim=(rows, K.LANES), inputs=inputs, block_dim=K.ROW_BLOCK, device=self.device)

    # The row kernels: vectorized (``_fast``) when the shapes allow it, otherwise the general ones. The residual
    # stream ``x`` (and its gradient ``dx``) is FP32, the norm's output ``y`` (and ``dy``) in the activation precision.

    @property
    def fast(self) -> bool:
        return self.vectorize and all(F.fits(sh, self.AT) for sh in self.cfg.shapes)

    def norm_forward(self, rows, x, w, y, copy=None, rstd=None) -> None:
        C, eps = self.cfg.width, self.cfg.eps
        flags = [int(copy is not None), rstd if rstd is not None else self._dummy, int(rstd is not None)]
        copy = x if copy is None else copy
        if self.fast:
            n = F.NORM_VW
            kernel = F.rms_forward(C, eps, x.dtype, y.dtype)
            self._rows(kernel, rows, [F.view(x, n), w, F.view(y, n), F.view(copy, n), *flags])
        else:
            self._rows(K.rms_forward(C, eps), rows, [x, w, y, copy, *flags])

    def norm_backward(self, rows, x, rstd, w, dy, dx, dx16, accumulate: bool) -> None:
        C = self.cfg.width
        write16 = int(dx16 is not dx)
        if self.fast:
            n = F.NORM_VW
            args = [F.view(x, n), rstd, w, F.view(dy, n), F.view(dx, n), int(accumulate), F.view(dx16, n), write16]
            self._rows(F.rms_backward(C, x.dtype, dy.dtype), rows, args)
        else:
            self._rows(K.rms_backward(C), rows, [x, rstd, w, dy, dx, int(accumulate), dx16, write16])

    def norm_weight_grad(self, rows, dy, x, rstd, out, chunk: int = 512) -> None:
        blocks = (rows + chunk - 1) // chunk
        if self.fast:
            args = [F.view(dy, 2), F.view(x, 2), rstd, rows, chunk, out]
            wp.launch(F.colsum_norm, dim=(blocks, out.shape[0] // 2), inputs=args, device=self.device)
        else:
            wp.launch(
                K.colsum_norm, dim=(blocks, out.shape[0]), inputs=[dy, x, rstd, rows, chunk, out], device=self.device
            )

    def mix_forward(self, sh, frames, rows, P, bias, M, prob) -> None:
        if self.fast:
            n = F.width(self.AT)
            args = [F.view(P, 2), F.view(P, n), bias, F.view(M, 2), F.view(M, n), prob]
            self._rows(F.attention_forward(sh, frames, self.AT, swiglu=not self.split_swiglu), rows, args)
            if self.split_swiglu:
                kernel = F.swiglu_forward(sh, self.AT)
                wp.launch(kernel, dim=(rows, sh.F // n), inputs=[F.view(P, n), F.view(M, n)], device=self.device)
        else:
            self._rows(K.attention_forward(sh, frames), rows, [P, bias, M, prob])

    def mix_backward(self, sh, frames, rows, P, dM, prob, dP, ds) -> None:
        if self.fast:
            n = F.width(self.AT)
            args = [F.view(P, 2), F.view(P, n), F.view(dM, 2), F.view(dM, n), prob, F.view(dP, 2), F.view(dP, n), ds]
            self._rows(F.attention_backward_query(sh, frames, self.AT, swiglu=not self.split_swiglu), rows, args)
            if self.split_swiglu:
                args = [F.view(P, n), F.view(dM, n), F.view(dP, n)]
                wp.launch(F.swiglu_backward(sh, self.AT), dim=(rows, sh.F // n), inputs=args, device=self.device)
            args = [F.view(P, 2), F.view(dM, 2), prob, ds, F.view(dP, 2)]
            self._rows(F.attention_backward_key(sh, frames, self.AT), rows, args)
        else:
            self._rows(K.attention_backward_query(sh, frames), rows, [P, dM, prob, dP, ds])
            self._rows(K.attention_backward_key(sh, frames), rows, [P, dM, prob, ds, dP])

    def mix_step(self, sh, rows, P, bias, ring, steps, M) -> None:
        if self.fast:
            n = F.width(self.AT)
            if self.split_swiglu_step:
                # one warp per world and head, then SwiGLU over 16-byte vectors
                args = [F.view(P, 2), bias, F.view(ring, 2), steps, F.view(M, 2)]
                self._rows(F.attention_step_heads(sh, self.AT), rows * sh.H, args)
                if self.AT == wp.bfloat16:
                    wp.launch(F.swiglu_forward_bf16(sh), dim=(rows, sh.F // 8), inputs=[P, M], device=self.device)
                else:
                    kernel = F.swiglu_forward(sh, self.AT)
                    wp.launch(kernel, dim=(rows, sh.F // n), inputs=[F.view(P, n), F.view(M, n)], device=self.device)
            else:
                args = [F.view(P, 2), F.view(P, n), bias, F.view(ring, 2), steps, F.view(M, 2), F.view(M, n)]
                self._rows(F.attention_step(sh, self.AT), rows, args)
        else:
            self._rows(K.attention_step(sh), rows, [P, bias, ring, steps, M])

    def stepper(self, worlds: int) -> FlashStepper:
        """A rolling inference step for ``worlds`` worlds."""
        return FlashStepper(self, worlds)

    def trainer(self, windows: int, frames: int, **options: Any) -> FlashTrainer:
        """A training step on ``windows`` windows of ``frames`` frames. ``options`` as for :class:`FlashTrainer`."""
        return FlashTrainer(self, windows, frames, **options)


class _Graphed:
    """Runs ``self._record()`` once to compile kernels and plan GEMMs, restores the state it changed, then captures it
    in a CUDA graph that :meth:`run` replays."""

    graph = None

    def _state(self) -> list[wp.array]:
        return []

    def run(self) -> None:
        if self.graph is None:
            saved = [wp.clone(a) for a in self._state()]
            self._record()
            wp.synchronize_device(self.model.device)
            for a, s in zip(self._state(), saved, strict=True):
                wp.copy(a, s)
            with wp.ScopedCapture(device=self.model.device) as capture:
                self._record()
            self.graph = capture.graph
        wp.capture_launch(self.graph)


class FlashStepper(_Graphed):
    """The rolling step of :meth:`FlashNeRD.predict` from the system's features: normalize and clamp the features,
    step the network over its rings of keys and values and denormalize the outputs, for one frame of every world, in
    one CUDA graph. The history is laid out as ``FlashNeRD.history()``: one FP32 ring ``[worlds, span, 2 * head_dim]``
    per block (:attr:`rings`) and the frame counts (:attr:`steps`, int64).

    Write the features ``[worlds, features]`` (``nerd.system.features(frames)``) into :attr:`x`, call :meth:`step`,
    read :attr:`pred` ``[worlds, outputs]``.
    """

    def __init__(self, model: WarpFlashNeRD, worlds: int) -> None:
        self.model = m = model
        cfg, dev, AT = m.cfg, m.device, m.AT
        C, R, NFP, NOP = cfg.width, cfg.head_hidden, m.NFP, m.NOP
        self.worlds = B = worlds
        z = lambda *s, dt=AT: wp.zeros(s, dtype=dt, device=dev)  # noqa: E731
        self.x = z(B, cfg.features, dt=float)
        self.pred = z(B, cfg.outputs, dt=float)
        self.RD = z(B, C + NFP)  # [RMSNorm(h) | x]
        self.RO = z(B, R + NFP)  # [ReLU(hidden) | x]
        self.h = z(B, C, dt=float)  # the residual stream, FP32
        self.zb = z(B, C)
        self.P = [z(B, sh.packed) for sh in cfg.shapes]
        self.M = [z(B, sh.merged) for sh in cfg.shapes]
        self.rings = [z(B, s, 2 * cfg.head_dim, dt=float) for s in cfg.spans]
        self.steps = wp.zeros(B, dtype=wp.int64, device=dev)
        self.out = z(B, NOP, dt=float)

    def _state(self) -> list[wp.array]:
        return [*self.rings, self.steps]

    def _record(self) -> None:
        m, cfg, B, dev = self.model, self.model.cfg, self.worlds, self.model.device
        C, R = cfg.width, cfg.head_hidden
        xa, xb = self.RD[:, C:], self.RO[:, R:]
        wp.launch(
            K.normalize_inputs, dim=(B, m.NFP), inputs=[self.x, m.in_mean, m.in_std, cfg.features, xa, xb], device=dev
        )
        m._gemm(xa, m.P16["W_e"], self.h, bias=m.P["b_e"])
        for i, sh in enumerate(cfg.shapes):
            m.norm_forward(B, self.h, m.P[f"norm{i}"], self.zb)
            m._gemm(self.zb, m.P16[f"W_in{i}"], self.P[i])
            m.mix_step(sh, B, self.P[i], m.P[f"bias{i}"], self.rings[i], self.steps, self.M[i])
            m._gemm(self.M[i], m.P16[f"W_out{i}"], self.h, beta=1.0)
        m.norm_forward(B, self.h, m.P["norm"], self.RD[:, :C])
        m._gemm(self.RD, m.P16["W_h"], self.RO[:, :R], bias=m.P16["b_h"], activation="relu")
        m._gemm(self.RO, m.P16["W_od"], self.out, bias=m.b_sum)
        wp.launch(
            K.denormalize_outputs,
            dim=(B, cfg.outputs),
            inputs=[self.out, m.out_std, m.out_mean, self.pred, self.steps],
            device=dev,
        )

    def step(self) -> wp.array:
        """Predict the next frame of every world from :attr:`x` and update the history. Returns :attr:`pred`."""
        self.run()
        return self.pred

    def reset(self, mask: wp.array | None = None) -> None:
        """Forget the history of the worlds where ``mask`` (int32 or bool ``[worlds]``) is set, or of all worlds, as
        :meth:`FlashNeRD.reset_history`."""
        if mask is None:
            for ring in self.rings:
                ring.zero_()
            self.steps.zero_()
            return
        if mask.dtype != wp.int32:
            mask = wp.array(mask.numpy().astype(np.int32), device=self.model.device)
        for i, ring in enumerate(self.rings):
            flat = ring.reshape((self.worlds, -1))
            last = int(i == len(self.rings) - 1)
            wp.launch(K.reset_worlds, dim=flat.shape, inputs=[mask, self.steps, flat, last], device=self.model.device)

    def history(self) -> dict[str, torch.Tensor]:
        """The history as ``FlashNeRD.history()`` holds it: ``ring{i}`` and ``step``, as PyTorch tensors sharing the
        Warp arrays' memory."""
        out = {f"ring{i}": wp.to_torch(ring) for i, ring in enumerate(self.rings)}
        out["step"] = wp.to_torch(self.steps)
        return out


class FlashTrainer(_Graphed):
    """A whole training step of a FlashNeRD in one CUDA graph: forward pass over windows, ``LossOneStep``'s mean
    absolute (or squared) error of the normalized predictions over the frames that count, backward pass, optional
    gradient clipping and the optimizer (``create_optimizer``: Muon for the network's hidden weights and AdamW for the
    rest, or AdamW), with an optional cosine-annealed learning rate as ``CosineAnnealingLR``. The system's feature
    extraction and labels stay with PyTorch.

    Write the features ``[windows * frames, features]`` (``nerd.system.features(current)``) into :attr:`x`, the raw
    labels ``[windows * frames, outputs]`` (``nerd.prediction.label(nerd.system, current, following)``) into :attr:`y`
    and the episode starts ``[windows]`` into :attr:`first`, call :meth:`step`, read :attr:`loss`.

    Args:
        model: The network.
        windows: Windows per batch.
        frames: Frames per window.
        optimizer: ``"muon"`` or ``"adamw"``.
        lr: Learning rate.
        weight_decay: Decoupled weight decay.
        momentum: Muon's momentum.
        betas: AdamW's averaging rates.
        eps: AdamW's epsilon.
        ns_steps: Newton-Schulz iterations of Muon.
        max_norm: Clip the global gradient norm to this (0, newton-neural's training loop, disables it).
        absolute: Mean absolute error (else squared).
        cosine: ``(steps, eta_min)`` of a cosine-annealed learning rate, as ``CosineAnnealingLR``. Constant if omitted.
    """

    def __init__(
        self,
        model: WarpFlashNeRD,
        windows: int,
        frames: int,
        *,
        optimizer: str = "muon",
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        ns_steps: int = 5,
        max_norm: float = 0.0,
        absolute: bool = True,
        cosine: tuple[int, float] | None = None,
    ) -> None:
        if optimizer not in ("muon", "adamw"):
            raise ValueError(f"unknown optimizer {optimizer!r}")
        self.model = m = model
        cfg, dev, AT = m.cfg, m.device, m.AT
        C, R, NFP, NOP = cfg.width, cfg.head_hidden, m.NFP, m.NOP
        self.windows, self.frames = windows, frames
        self.rows = N = windows * frames
        self.optimizer, self.lr, self.weight_decay, self.momentum = optimizer, lr, weight_decay, momentum
        self.betas, self.eps, self.ns_steps, self.max_norm, self.absolute = betas, eps, ns_steps, max_norm, absolute
        self.cosine = cosine
        z = lambda *s, dt=AT: wp.zeros(s, dtype=dt, device=dev)  # noqa: E731
        L = len(cfg.spans)
        self.x = z(N, cfg.features, dt=float)
        self.y = z(N, cfg.outputs, dt=float)
        self.first = wp.zeros(windows, dtype=wp.int32, device=dev)
        self.RD = z(N, C + NFP)
        self.RO = z(N, R + NFP)
        self.H = [z(N, C, dt=float) for _ in range(L + 1)]  # the residual stream, FP32
        self.Z = [z(N, C) for _ in range(L)]
        self.P = [z(N, sh.packed) for sh in cfg.shapes]
        self.M = [z(N, sh.merged) for sh in cfg.shapes]
        self.prob = [z(N, sh.H * sh.S, dt=float) for sh in cfg.shapes]
        self.rstd = [z(N, dt=float) for _ in range(L + 1)]
        self.out = z(N, NOP, dt=float)
        self.dout = z(N, NOP)
        self.dA = z(N, R)
        self.dH = z(N, C, dt=float)
        self.dH16 = z(N, C) if m.lowp else self.dH  # the residual gradient for the GEMMs
        self.dZ = z(N, C)
        self.dP = z(N, max(sh.packed for sh in cfg.shapes))
        self.dM = z(N, max(sh.merged for sh in cfg.shapes))
        self.ds = z(N, max(sh.H * sh.S for sh in cfg.shapes), dt=float)
        self.count = z(1, dt=float)
        self.loss = z(1, dt=float)
        # optimizer state
        self.g = wp.zeros(m.count, dtype=float, device=dev)
        self.G = {n: m._view(self.g, s) for n, s in m.specs.items()}
        self.mom = wp.zeros(m.count, dtype=float, device=dev)
        self.var = wp.zeros(m.count, dtype=float, device=dev)
        self.opt_step = z(1, dt=float)
        self.lr_now = wp.full(1, lr, dtype=float, device=dev)
        self.sumsq = z(1, dt=float)
        self._atomic_grads = wp.array(ptr=self.g.ptr, shape=(m.atomic_end,), dtype=float, device=dev)
        self.muon_groups = []
        if optimizer == "muon":
            for names in ([f"W_in{i}" for i in range(L)], [f"W_out{i}" for i in range(L)], ["W_h"]):
                specs = [m.specs[n] for n in names]
                # one batched array per group of equal shapes (the blocks' matrices)
                for shape in dict.fromkeys(s.shape for s in specs):
                    same = [s for s in specs if s.shape == shape]
                    lo, size = same[0].offset, same[0].size
                    assert all(s.offset == lo + k * size for k, s in enumerate(same)), "Muon group is not contiguous"
                    rows, cols = shape
                    gram = min(rows, cols)
                    self.muon_groups.append(
                        dict(
                            lo=lo,
                            size=size,
                            count=len(same),
                            shape=shape,
                            scale=0.2 * math.sqrt(max(same[0].true_shape)),
                            x=wp.zeros((len(same), rows, cols), dtype=wp.bfloat16, device=dev),
                            x2=wp.zeros((len(same), rows, cols), dtype=wp.bfloat16, device=dev),
                            a=wp.zeros((len(same), gram, gram), dtype=wp.bfloat16, device=dev),
                            b=wp.zeros((len(same), gram, gram), dtype=wp.bfloat16, device=dev),
                            norms=wp.zeros(len(same), dtype=float, device=dev),
                        )
                    )

    def _state(self) -> list[wp.array]:
        return [self.model.p, self.model.p16, self.model.b_sum, self.mom, self.var, self.opt_step, self.lr_now]

    # -- the step ----------------------------------------------------------------------------------------------------

    def _record(self) -> None:
        self._forward()
        self._backward()
        self._optimize()

    def _forward(self) -> None:
        m, cfg, N, dev = self.model, self.model.cfg, self.rows, self.model.device
        C, R, T = cfg.width, cfg.head_hidden, self.frames
        xa, xb = self.RD[:, C:], self.RO[:, R:]
        wp.launch(
            K.normalize_inputs, dim=(N, m.NFP), inputs=[self.x, m.in_mean, m.in_std, cfg.features, xa, xb], device=dev
        )
        m._gemm(xa, m.P16["W_e"], self.H[0], bias=m.P["b_e"])
        for i, sh in enumerate(cfg.shapes):
            # Z = RMSNorm(h_i), h_{i+1} = h_i, then h_{i+1} += mix(Z W_in) W_out
            m.norm_forward(N, self.H[i], m.P[f"norm{i}"], self.Z[i], copy=self.H[i + 1], rstd=self.rstd[i])
            m._gemm(self.Z[i], m.P16[f"W_in{i}"], self.P[i])
            m.mix_forward(sh, T, N, self.P[i], m.P[f"bias{i}"], self.M[i], self.prob[i])
            m._gemm(self.M[i], m.P16[f"W_out{i}"], self.H[i + 1], beta=1.0)
        L = len(cfg.shapes)
        m.norm_forward(N, self.H[L], m.P["norm"], self.RD[:, :C], rstd=self.rstd[L])
        m._gemm(self.RD, m.P16["W_h"], self.RO[:, :R], bias=m.P16["b_h"], activation="relu")
        m._gemm(self.RO, m.P16["W_od"], self.out, bias=m.b_sum)
        self.loss.zero_()
        wp.launch_tiled(
            K.mask_count,
            dim=[1],
            inputs=[self.first, self.windows, T, cfg.receptive_field, self.count],
            block_dim=K.BLOCK,
            device=dev,
        )
        wp.launch_tiled(
            K.window_loss(cfg.outputs, self.absolute),
            dim=[(N + K.BLOCK - 1) // K.BLOCK],
            inputs=[
                self.out,
                self.y,
                m.out_mean,
                m.out_std,
                self.first,
                N,
                T,
                cfg.receptive_field,
                self.count,
                self.dout,
                self.loss,
            ],
            block_dim=K.BLOCK,
            device=dev,
        )

    def _backward(self) -> None:
        m, cfg, N, dev = self.model, self.model.cfg, self.rows, self.model.device
        C, R, T, L = cfg.width, cfg.head_hidden, self.frames, len(cfg.shapes)
        G = self.G
        self._atomic_grads.zero_()
        # readout: out = [ReLU(hidden) | x] W_od + b, hidden = [RMSNorm(h_L) | x] W_h + b_h
        m._gemm(self.RO, self.dout, G["W_od"], trans_a=True, bias_grad=G["b_o"])
        wp.launch(K.copy_vector, dim=m.NOP, inputs=[G["b_o"], G["b_d"]], device=dev)
        m._gemm(self.dout, m.P16["W_od"][:R], self.dA, trans_b=True)
        wp.launch(K.relu_backward, dim=(N, R), inputs=[self.RO[:, :R], self.dA], device=dev)
        m._gemm(self.RD, self.dA, G["W_h"], trans_a=True, bias_grad=G["b_h"])
        m._gemm(self.dA, m.P16["W_h"][:C], self.dZ, trans_b=True)
        m.norm_backward(N, self.H[L], self.rstd[L], m.P["norm"], self.dZ, self.dH, self.dH16, accumulate=False)
        m.norm_weight_grad(N, self.dZ, self.H[L], self.rstd[L], G["norm"])
        for i in reversed(range(L)):
            sh = cfg.shapes[i]
            dM, dP = self.dM[:, : sh.merged], self.dP[:, : sh.packed]
            ds = self.ds[:, : sh.H * sh.S]
            m._gemm(self.M[i], self.dH16, G[f"W_out{i}"], trans_a=True)
            m._gemm(self.dH16, m.P16[f"W_out{i}"], dM, trans_b=True)
            m.mix_backward(sh, T, N, self.P[i], dM, self.prob[i], dP, ds)
            wp.launch(K.colsum, dim=((N + 511) // 512, sh.H * sh.S), inputs=[ds, N, 512, G[f"bias{i}"]], device=dev)
            m._gemm(self.Z[i], dP, G[f"W_in{i}"], trans_a=True)
            m._gemm(dP, m.P16[f"W_in{i}"], self.dZ, trans_b=True)
            m.norm_backward(N, self.H[i], self.rstd[i], m.P[f"norm{i}"], self.dZ, self.dH, self.dH16, accumulate=True)
            m.norm_weight_grad(N, self.dZ, self.H[i], self.rstd[i], G[f"norm{i}"])
        m._gemm(self.RD[:, C:], self.dH16, G["W_e"], trans_a=True, bias_grad=G["b_e"])

    def _optimize(self) -> None:
        m, dev = self.model, self.model.device
        b1, b2 = self.betas
        blocks = 256
        self.sumsq.zero_()
        if self.max_norm > 0.0:
            wp.launch_tiled(
                K.sum_squares,
                dim=[blocks],
                inputs=[self.g, 0, m.count, blocks * K.BLOCK, self.sumsq, 0],
                block_dim=K.BLOCK,
                device=dev,
            )
        steps, eta_min = self.cosine if self.cosine else (1, self.lr)
        wp.launch(
            K.advance_schedule,
            dim=1,
            inputs=[self.opt_step, self.lr_now, self.lr, eta_min, float(steps), int(self.cosine is not None)],
            device=dev,
        )
        adam_end = m.adam_end if self.optimizer == "muon" else m.count
        wp.launch(
            K.adamw,
            dim=adam_end,
            inputs=[
                m.p,
                self.g,
                self.mom,
                self.var,
                m.p16,
                int(m.lowp),
                0,
                self.opt_step,
                self.lr_now,
                self.sumsq,
                self.max_norm,
                self.weight_decay,
                b1,
                b2,
                self.eps,
            ],
            device=dev,
        )
        a, b, c = _NEWTON_SCHULZ
        for grp in self.muon_groups:
            lo, size, count = grp["lo"], grp["size"], grp["count"]
            total = size * count
            wp.launch(
                K.muon_momentum,
                dim=total,
                inputs=[self.g, self.mom, self.var, lo, self.sumsq, self.max_norm, self.momentum],
                device=dev,
            )
            grp["norms"].zero_()
            per = max(1, min(64, size // (K.BLOCK * 16)))
            for k in range(count):
                wp.launch_tiled(
                    K.sum_squares,
                    dim=[per],
                    inputs=[self.var, lo + k * size, lo + (k + 1) * size, per * K.BLOCK, grp["norms"], k],
                    block_dim=K.BLOCK,
                    device=dev,
                )
            x, x2, ga, gb = grp["x"], grp["x2"], grp["a"], grp["b"]
            wp.launch(K.muon_normalize, dim=total, inputs=[self.var, lo, size, grp["norms"], x.flatten()], device=dev)
            rows, cols = grp["shape"]
            for _ in range(self.ns_steps):
                # wide x: x <- a x + (b G + c G^2) x with G = x x^T; tall x: the same on x^T, x <- a x + x (b G + c G^2)
                if rows <= cols:
                    linalg.gemm(x, x, ga, trans_b=True, record_tape=False)
                else:
                    linalg.gemm(x, x, ga, trans_a=True, record_tape=False)
                wp.copy(gb, ga)
                linalg.gemm(ga, ga, gb, alpha=c, beta=b, record_tape=False)
                wp.copy(x2, x)
                if rows <= cols:
                    linalg.gemm(gb, x, x2, beta=a, record_tape=False)
                else:
                    linalg.gemm(x, gb, x2, beta=a, record_tape=False)
                x, x2 = x2, x
            wp.launch(
                K.muon_update,
                dim=total,
                inputs=[m.p, x.flatten(), m.p16, int(m.lowp), lo, self.lr_now, self.weight_decay, grp["scale"]],
                device=dev,
            )
        wp.launch(K.add_vectors, dim=m.NOP, inputs=[m.P["b_o"], m.P["b_d"], m.b_sum], device=dev)

    def step(self) -> wp.array:
        """One training step on :attr:`x`, :attr:`y` and :attr:`first`. Returns the loss of the step's forward
        pass, ``[1]`` on the device."""
        self.run()
        return self.loss

    def forward_only(self) -> wp.array:
        """The loss of :attr:`x`, :attr:`y` and :attr:`first` without training (not captured)."""
        self._forward()
        return self.loss

    def gradients_only(self) -> wp.array:
        """Forward and backward without the optimizer (not captured): fills :attr:`g`."""
        self._forward()
        self._backward()
        return self.g
