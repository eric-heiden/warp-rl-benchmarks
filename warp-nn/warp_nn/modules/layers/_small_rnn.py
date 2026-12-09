# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-sample kernels for small recurrent cells (e.g. Newton's 8-unit LSTM and 4-unit GRU actuator networks).

For small input and hidden sizes, the tiled GEMMs of the generic cell kernels are mostly padding. These kernels
stage the (full) weight matrices in shared memory once per block and let every thread evaluate one batch element
with fully unrolled gate computations (the states stay in registers). They are forward-only: the cell modules use
them only when no ``wp.Tape`` is recording.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile

import warp as wp

BLOCK_DIM = 128
MAX_UNROLLED_FMAS = 512

_kernels: dict = {}


def usable(input_size: int, hidden_size: int, gates: int, *arrays) -> bool:
    """Whether the small-cell kernel can evaluate a cell with these sizes and arrays (forward pass only)."""
    if os.environ.get("WARP_NN_SMALL_RNN", "1") == "0":
        return False
    if wp._src.context.runtime is not None and wp._src.context.runtime.tape is not None:
        return False
    if gates * hidden_size * (input_size + hidden_size) > MAX_UNROLLED_FMAS:
        return False
    return all(a.device.is_cuda and a.dtype == wp.float32 for a in arrays if a is not None)


def _source(kind: str, I: int, H: int, has_bias: bool, final: bool) -> str:
    G = 4 if kind == "lstm" else 3
    p = ["x: wp.array2d[float]", "h: wp.array2d[float]"]
    if kind == "lstm":
        p.append("c: wp.array2d[float]")
    p += ["w_ih: wp.array2d[float]", "w_hh: wp.array2d[float]"]
    if has_bias:
        p += ["b_ih: wp.array2d[float]", "b_hh: wp.array2d[float]"]
    p.append("h_out: wp.array2d[float]")
    if kind == "lstm":
        p.append("c_out: wp.array2d[float]")
    if final:
        # also write the states to the final hidden (and cell) state arrays (saves copying them afterwards)
        p.append("h_fin: wp.array2d[float]")
        if kind == "lstm":
            p.append("c_fin: wp.array2d[float]")
    L = [
        "import warp as wp",
        "",
        "",
        "@wp.func",
        "def sigmoid(x: float):",
        "    if x < 0.0:",
        "        e = wp.exp(x)",
        "        return e / (1.0 + e)",
        "    return 1.0 / (1.0 + wp.exp(-x))",
        "",
        "",
        f'@wp.kernel(module="unique", enable_backward=False, module_options={{"max_unroll": {max(I, H, G * H) + 1}}})',
        f"def cell({', '.join(p)}):",
        "    blk, t = wp.tid()",
        f'    wi = wp.tile_load(w_ih, shape=({G * H}, {I}), storage="shared")',
        f'    wh = wp.tile_load(w_hh, shape=({G * H}, {H}), storage="shared")',
    ]
    if has_bias:
        L += [
            f'    bi = wp.tile_load(b_ih, shape=({G * H}, 1), storage="shared")',
            f'    bh = wp.tile_load(b_hh, shape=({G * H}, 1), storage="shared")',
        ]
    L += [
        f"    n = blk * {BLOCK_DIM} + t",
        "    if n >= x.shape[0]:",
        "        return",
        f"    xv = wp.vector(dtype=float, length={I})",
        f"    for i in range({I}):",
        "        xv[i] = x[n, i]",
        f"    hv = wp.vector(dtype=float, length={H})",
        f"    for k in range({H}):",
        "        hv[k] = h[n, k]",
    ]

    def dot(row: int, mat: str, vec: str, size: int) -> str:
        return " + ".join(f"{mat}[{row}, {i}] * {vec}[{i}]" for i in range(size))

    for j in range(H):
        rows = [g * H + j for g in range(G)]
        for g, r in enumerate(rows):
            bias_i = f"bi[{r}, 0] + " if has_bias else ""
            bias_h = f"bh[{r}, 0] + " if has_bias else ""
            L.append(f"    gi{g}_{j} = {bias_i}{dot(r, 'wi', 'xv', I)}")
            L.append(f"    gh{g}_{j} = {bias_h}{dot(r, 'wh', 'hv', H)}")
        if kind == "lstm":
            # gates: input, forget, cell (g), output
            L += [
                f"    cn_{j} = sigmoid(gi1_{j} + gh1_{j}) * c[n, {j}] + sigmoid(gi0_{j} + gh0_{j}) * wp.tanh(gi2_{j} + gh2_{j})",
                f"    c_out[n, {j}] = cn_{j}",
                f"    hn_{j} = sigmoid(gi3_{j} + gh3_{j}) * wp.tanh(cn_{j})",
                f"    h_out[n, {j}] = hn_{j}",
            ]
            if final:
                L += [f"    c_fin[n, {j}] = cn_{j}", f"    h_fin[n, {j}] = hn_{j}"]
        else:
            # gates: reset (r), update (z), new (n)
            L += [
                f"    r_{j} = sigmoid(gi0_{j} + gh0_{j})",
                f"    z_{j} = sigmoid(gi1_{j} + gh1_{j})",
                f"    nn_{j} = wp.tanh(gi2_{j} + r_{j} * gh2_{j})",
                f"    hn_{j} = (1.0 - z_{j}) * nn_{j} + z_{j} * hv[{j}]",
                f"    h_out[n, {j}] = hn_{j}",
            ]
            if final:
                L.append(f"    h_fin[n, {j}] = hn_{j}")
    return "\n".join(L) + "\n"


def get_kernel(kind: str, input_size: int, hidden_size: int, has_bias: bool, final: bool = False):
    key = (kind, input_size, hidden_size, has_bias, final)
    if key in _kernels:
        return _kernels[key]
    src = _source(kind, input_size, hidden_size, has_bias, final)
    digest = hashlib.sha1(src.encode()).hexdigest()[:16]
    cache_dir = os.path.join(tempfile.gettempdir(), f"warp_nn_fused_{os.getuid() if hasattr(os, 'getuid') else 0}")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"small_{kind}_{digest}.py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(src)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"warp_nn_small_{kind}_{digest}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _kernels[key] = mod.cell
    return mod.cell


def launch_lstm(input, h, c, w_ih, w_hh, b_ih, b_hh, h_out, c_out, final=None):
    """Evaluate an LSTM cell; ``final`` optionally gives ``(h_fin, c_fin)`` arrays that also receive the new states."""
    I, H = w_ih.shape[1], w_hh.shape[1]
    kernel = get_kernel("lstm", I, H, b_ih is not None, final is not None)
    args = [input, h, c, w_ih, w_hh] + ([b_ih, b_hh] if b_ih is not None else []) + [h_out, c_out] + list(final or ())
    blocks = (input.shape[0] + BLOCK_DIM - 1) // BLOCK_DIM
    wp.launch_tiled(kernel, dim=[blocks], inputs=args, block_dim=BLOCK_DIM, device=input.device)


def launch_gru(input, h, w_ih, w_hh, b_ih, b_hh, h_out, final=None):
    """Evaluate a GRU cell; ``final`` optionally gives an ``h_fin`` array that also receives the new state."""
    I, H = w_ih.shape[1], w_hh.shape[1]
    kernel = get_kernel("gru", I, H, b_ih is not None, final is not None)
    args = [input, h, w_ih, w_hh] + ([b_ih, b_hh] if b_ih is not None else []) + [h_out] + ([final] if final is not None else [])
    blocks = (input.shape[0] + BLOCK_DIM - 1) // BLOCK_DIM
    wp.launch_tiled(kernel, dim=[blocks], inputs=args, block_dim=BLOCK_DIM, device=input.device)
