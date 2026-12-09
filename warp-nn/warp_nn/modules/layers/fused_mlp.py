# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused evaluation of small multilayer perceptrons.

A :py:class:`~warp_nn.modules.layers.Sequential` made of :py:class:`~warp_nn.modules.layers.Linear` layers and
element-wise activations whose layers are all narrow (e.g. Newton's actuator networks, 2 -> 32 -> 32 -> 32 -> 1) is
evaluated by a single kernel in which every thread computes one sample: the hidden activations live in registers
(the loops are fully unrolled with static sizes) and the weights are read through the cache, where all the threads
of a warp read the same element. This replaces one tiled GEMM kernel per layer (whose tiles are mostly padding for
such small layers) and one kernel per activation.

The fused kernel is forward-only: while a ``wp.Tape`` is recording, the container evaluates its modules one by one so
that their gradients are recorded as usual.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import os
import sys
import tempfile

import warp as wp

MAX_FUSED_WIDTH = 64
"""Largest layer width (input, hidden or output features) evaluated by the fused kernel."""

MAX_FUSED_LAYERS = 8
"""Largest number of linear layers evaluated by the fused kernel."""

_kernels: dict = {}


def _activation_function(module):
    """Return the ``wp.func`` of an element-wise activation module (or ``None`` if not fusible)."""
    name = type(module).__name__
    if name == "Identity":
        return "identity"
    if name in ("Softmax", "LogSoftmax", "PReLU"):
        return None
    pymod = sys.modules.get(type(module).__module__)
    factory = getattr(pymod, "_create_function", None)
    if factory is None:
        return None
    kwargs = {}
    for param in inspect.signature(factory).parameters.values():
        if param.kind is not inspect.Parameter.KEYWORD_ONLY:
            return None
        attr = "_" + param.name
        if not hasattr(module, attr):
            return None
        kwargs[param.name] = getattr(module, attr)
    try:
        return factory(**kwargs)
    except TypeError:
        return None


def plan_fusion(modules):
    """Return ``(linears, activations)`` if ``modules`` form a fusible MLP, else ``None``.

    ``activations[k]`` is the activation applied after ``linears[k]`` (or ``None``).
    """
    from warp_nn.modules.layers.linear import Linear  # noqa: PLC0415

    linears, acts = [], []
    for m in modules:
        if isinstance(m, Linear):
            linears.append(m)
            acts.append(None)
        else:
            fn = _activation_function(m)
            if fn is None or not linears or acts[-1] is not None:
                return None
            acts[-1] = fn
    if not linears or len(linears) > MAX_FUSED_LAYERS:
        return None
    sizes = [linears[0].in_features] + [lin.out_features for lin in linears]
    for a, b in zip(linears[:-1], linears[1:]):
        if a.out_features != b.in_features:
            return None
    if max(sizes) > MAX_FUSED_WIDTH:
        return None
    return linears, acts


BLOCK_DIM = 128
"""Threads (samples) per block of the fused kernel."""


def _source(sizes, has_bias, act_ids):
    """Kernel source for the given layer sizes (activations are passed in as ``ACT<k>`` functions).

    Every block stages the weights in shared memory (static tile shapes, so element addresses are compile-time
    offsets), and every thread evaluates one sample: the loop over a layer's inputs is unrolled (the previous
    activations stay in registers) while the loop over its outputs is not, which keeps the kernel small enough for
    the instruction cache.
    """
    L = len(sizes) - 1
    params = ["x: wp.array2d[float]"]
    for k in range(L):
        params.append(f"w{k}: wp.array2d[float]")
        if has_bias[k]:
            params.append(f"b{k}: wp.array2d[float]")
    params += ["out: wp.array2d[float]", "nout: wp.array[int]"]
    lines = ["import warp as wp", "", "", "def build(ACTS):"]
    for k in range(L):
        lines.append(f"    ACT{k} = ACTS[{k}]")
    lines += [
        "",
        f'    @wp.kernel(module="unique", enable_backward=False, module_options={{"max_unroll": {max(sizes) + 1}}})',
        f"    def fused_mlp({', '.join(params)}):",
        "        blk, t = wp.tid()",
    ]
    for k in range(L):
        lines.append(f'        wt{k} = wp.tile_load(w{k}, shape=({sizes[k + 1]}, {sizes[k]}), storage="shared")')
        if has_bias[k]:
            lines.append(f'        bt{k} = wp.tile_load(b{k}, shape=({sizes[k + 1]}, 1), storage="shared")')
    lines += [
        f"        n = blk * {BLOCK_DIM} + t",
        "        if n < x.shape[0]:",
        f"            h0 = wp.vector(dtype=float, length={sizes[0]})",
        f"            for i in range({sizes[0]}):",
        "                h0[i] = x[n, i]",
    ]
    for k in range(L):
        fin, fout = sizes[k], sizes[k + 1]
        lines += [
            f"            o{k + 1} = wp.vector(dtype=float, length={fout})",
            # runtime trip count (nout[k] == fout): keeps the output loop rolled
            f"            for o in range(nout[{k}]):",
        ]
        # four independent partial sums shorten the dependency chain of each dot product
        lines.append(f"                a0 = bt{k}[o, 0]" if has_bias[k] else "                a0 = float(0.0)")
        lines += ["                a1 = float(0.0)", "                a2 = float(0.0)", "                a3 = float(0.0)"]
        for i in range(fin):
            lines.append(f"                a{i % 4} += wt{k}[o, {i}] * h{k}[{i}]")
        lines.append("                acc = (a0 + a1) + (a2 + a3)")
        if act_ids[k]:
            lines.append(f"                acc = wp.static(ACT{k})(acc)")
        lines.append(f"                o{k + 1}[o] = acc")
        # copy the outputs (written with a runtime index, so in local memory) into a register vector once
        lines += [f"            h{k + 1} = wp.vector(dtype=float, length={fout})", f"            for i in range({fout}):", f"                h{k + 1}[i] = o{k + 1}[i]"]
    lines += [f"            for o in range({sizes[-1]}):", f"                out[n, o] = h{L}[o]", "", "    return fused_mlp", ""]
    return "\n".join(lines)


def get_kernel(sizes, has_bias, acts):
    """Build (and cache) the fused kernel for an MLP with the given layer sizes and activations."""
    act_ids = [a is not None and a != "identity" for a in acts]
    key = (tuple(sizes), tuple(has_bias), tuple(id(a) if flag else 0 for a, flag in zip(acts, act_ids)))
    if key in _kernels:
        return _kernels[key][0]
    src = _source(sizes, has_bias, act_ids)
    digest = hashlib.sha1(src.encode()).hexdigest()[:16]
    cache_dir = os.path.join(tempfile.gettempdir(), f"warp_nn_fused_{os.getuid() if hasattr(os, 'getuid') else 0}")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"fused_mlp_{digest}.py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(src)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"warp_nn_fused_mlp_{digest}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kernel = mod.build([a if flag else None for a, flag in zip(acts, act_ids)])
    _kernels[key] = (kernel, acts)  # keep the activation functions alive (their ids are part of the key)
    return kernel


class FusedMLP:
    """Evaluate a fusible list of modules (see :py:func:`plan_fusion`) with a single kernel."""

    def __init__(self, linears, acts):
        self.linears = linears
        self.acts = acts
        self.sizes = [linears[0].in_features] + [lin.out_features for lin in linears]
        self.has_bias = [lin.bias is not None for lin in linears]
        self.kernel = get_kernel(self.sizes, self.has_bias, acts)
        # output sizes (a runtime loop bound), copied to the device here rather than during a graph capture
        self._nout = wp.array(self.sizes[1:], dtype=int, device=linears[0].weight.data.device)

    def __call__(self, input, output):
        args = [input]
        for lin, hb in zip(self.linears, self.has_bias):
            args.append(lin.weight.data)
            if hb:
                args.append(lin.bias.data)
        if self._nout.device != input.device:
            self._nout = wp.array(self.sizes[1:], dtype=int, device=input.device)
        args += [output, self._nout]
        blocks = (input.shape[0] + BLOCK_DIM - 1) // BLOCK_DIM
        wp.launch_tiled(self.kernel, dim=[blocks], inputs=args, block_dim=BLOCK_DIM, device=input.device)
        return output
