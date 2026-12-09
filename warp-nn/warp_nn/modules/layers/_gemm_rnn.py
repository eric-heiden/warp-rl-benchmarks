# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recurrent layers evaluated with cuBLASLt GEMMs (:func:`warp_nn.linalg.gemm`) and point-wise gate kernels.

A (multi-step) recurrent layer computes the input projections of all its time steps with a single GEMM, and every
time step with a GEMM (the hidden-state projection) followed by a point-wise kernel that combines the gates. All of
them are recorded on the active ``wp.Tape``: :func:`~warp_nn.linalg.gemm` records its adjoint GEMMs and the point-wise kernels have
simple per-element adjoints.
"""

from __future__ import annotations

import os

import warp as wp

from warp_nn import linalg
from warp_nn.utils import contiguous, copy, get_allow_tf32

GATES = {"lstm": 4, "gru": 3, "rnn": 1}


def usable(*arrays) -> bool:
    """Whether the GEMM-based path can evaluate a recurrent layer with these (CUDA float32) arrays."""
    if os.environ.get("WARP_NN_GEMM_RNN", "1") == "0":
        return False
    if not linalg.is_cublaslt_available():
        return False  # the fallback GEMM kernel is much slower than the tiled cell kernels
    return all(a.device.is_cuda and a.dtype == wp.float32 for a in arrays if a is not None)


@wp.func
def _sigmoid(x: float):
    if x < 0.0:
        e = wp.exp(x)
        return e / (1.0 + e)
    return 1.0 / (1.0 + wp.exp(-x))


@wp.kernel(module="unique")
def _lstm_pointwise(
    gx: wp.array2d[float],  # (batch, 4 * hidden): input projections (with bias)
    gh: wp.array2d[float],  # (batch, 4 * hidden): hidden-state projections (with bias)
    c: wp.array2d[float],
    h_out: wp.array2d[float],
    c_out: wp.array2d[float],
):
    n, j = wp.tid()
    H = c.shape[1]
    i = _sigmoid(gx[n, j] + gh[n, j])
    f = _sigmoid(gx[n, H + j] + gh[n, H + j])
    g = wp.tanh(gx[n, 2 * H + j] + gh[n, 2 * H + j])
    o = _sigmoid(gx[n, 3 * H + j] + gh[n, 3 * H + j])
    cn = f * c[n, j] + i * g
    c_out[n, j] = cn
    h_out[n, j] = o * wp.tanh(cn)


@wp.kernel(module="unique")
def _gru_pointwise(
    gx: wp.array2d[float],  # (batch, 3 * hidden)
    gh: wp.array2d[float],  # (batch, 3 * hidden)
    h: wp.array2d[float],
    h_out: wp.array2d[float],
):
    n, j = wp.tid()
    H = h.shape[1]
    r = _sigmoid(gx[n, j] + gh[n, j])
    z = _sigmoid(gx[n, H + j] + gh[n, H + j])
    nn = wp.tanh(gx[n, 2 * H + j] + r * gh[n, 2 * H + j])
    h_out[n, j] = (1.0 - z) * nn + z * h[n, j]


@wp.kernel(module="unique")
def _rnn_pointwise(gx: wp.array2d[float], gh: wp.array2d[float], h_out: wp.array2d[float]):
    n, j = wp.tid()
    h_out[n, j] = wp.tanh(gx[n, j] + gh[n, j])


def _flat(a: wp.array | None) -> wp.array | None:
    return None if a is None else a.flatten()


def allocate(kind: str, batch_size: int, sequence_length: int, hidden_size: int, requires_grad: bool, device):
    """Allocate the gate buffers of a layer direction: input projections ``(batch, T, G * H)`` and hidden-state
    projections ``(T, batch, G * H)`` (every time step has its own slice, so that the tape can backpropagate)."""
    gates = GATES[kind] * hidden_size
    # a list: the hand-written backward pass of the layers appends its buffers to it
    return [
        wp.empty((batch_size, sequence_length, gates), dtype=wp.float32, device=device, requires_grad=requires_grad),
        wp.empty((sequence_length, batch_size, gates), dtype=wp.float32, device=device, requires_grad=requires_grad),
    ]


def cell(kind: str, input, state, cell_state, w_ih, w_hh, b_ih, b_hh, gx, gh, h_out, c_out=None) -> None:
    """Evaluate one time step: ``gx`` (unless ``input`` is None, i.e. precomputed) and ``gh`` receive the
    projections (``(batch, G * H)`` arrays), then the point-wise kernel writes the new state(s)."""
    if input is not None:
        linalg.gemm(input, w_ih, gx, trans_b=True, bias=_flat(b_ih), tf32=get_allow_tf32())
    linalg.gemm(state, w_hh, gh, trans_b=True, bias=_flat(b_hh), tf32=get_allow_tf32())
    dim = (h_out.shape[0], h_out.shape[1])
    if kind == "lstm":
        wp.launch(_lstm_pointwise, dim=dim, inputs=[gx, gh, cell_state], outputs=[h_out, c_out], device=h_out.device)
    elif kind == "gru":
        wp.launch(_gru_pointwise, dim=dim, inputs=[gx, gh, state], outputs=[h_out], device=h_out.device)
    else:
        wp.launch(_rnn_pointwise, dim=dim, inputs=[gx, gh], outputs=[h_out], device=h_out.device)


def layer(kind: str, layer_input, parameters, state, cell_state, buffers, outputs, features, reverse: bool):
    """Evaluate one direction of a recurrent layer over the whole sequence.

    :param layer_input: The ``(batch, T, input_size)`` input sequence.
    :param parameters: The ``weight_ih``, ``weight_hh`` (and ``bias_ih``, ``bias_hh``) parameters.
    :param state: The initial hidden state, ``(batch, H)``.
    :param cell_state: The initial cell state (LSTM only), ``(batch, H)``.
    :param buffers: The gate buffers (see :py:func:`allocate`).
    :param outputs: ``(layer_output, cells)``: the ``(batch, T, D * H)`` layer output and (LSTM only) the
        ``(T, batch, H)`` cell states of this direction.
    :param features: The slice of the layer output features of this direction.
    :param reverse: Whether to process the sequence in reverse order.

    :return: The final hidden state and cell state (or None) views.
    """
    batch_size, sequence_length, input_size = layer_input.shape
    w_ih, w_hh = parameters["weight_ih"].data, parameters["weight_hh"].data
    b_ih = parameters["bias_ih"].data if "bias_ih" in parameters else None
    b_hh = parameters["bias_hh"].data if "bias_hh" in parameters else None
    if wp._src.context.runtime.tape is not None and CUSTOM_BACKWARD:
        return _layer_recorded(
            kind, layer_input, (w_ih, w_hh, b_ih, b_hh), state, cell_state, buffers, outputs, features, reverse
        )
    gx_all, gh_all = buffers[0], buffers[1]
    gates = gx_all.shape[2]
    # input projections of all the time steps at once
    flat_input = contiguous(layer_input).reshape((batch_size * sequence_length, input_size))
    linalg.gemm(flat_input, w_ih, gx_all.reshape((batch_size * sequence_length, gates)), trans_b=True, bias=_flat(b_ih), tf32=get_allow_tf32())
    layer_output, cells = outputs
    for t in reversed(range(sequence_length)) if reverse else range(sequence_length):
        h_out = layer_output[:, t, features]
        c_out = cells[t] if cells is not None else None
        cell(kind, None, state, cell_state, w_ih, w_hh, b_ih, b_hh, gx_all[:, t], gh_all[t], h_out, c_out)
        state, cell_state = h_out, c_out
    return state, cell_state


def finish(state, final_state, cell_state=None, final_cell_state=None) -> None:
    copy(state, final_state)
    if cell_state is not None:
        copy(cell_state, final_cell_state)



# ---------------------------------------------------------------------------------------------------------------------
# Hand-written backward pass of a layer direction (when recording on a tape)
#
# The forward pass is evaluated without recording its GEMMs and kernels; a single custom function is recorded instead.
# Every time step of the backward pass is a point-wise kernel (gate gradients, cell state gradient) and one GEMM
# (the hidden state gradient), and the weight and bias gradients of all the time steps are single GEMMs and column
# sums over the (batch * time) gate gradients, like cuDNN's recurrent layers.

CUSTOM_BACKWARD = os.environ.get("WARP_NN_GEMM_RNN_BACKWARD", "1") != "0"


def _gemm_no_record(*args, **kwargs):
    """:func:`warp_nn.linalg.gemm` without recording its adjoint on the active tape."""
    return linalg.gemm(*args, record_tape=False, **kwargs)


@wp.kernel(enable_backward=False, module="unique")
def _lstm_pointwise_backward(
    gx: wp.array2d[float],
    gh: wp.array2d[float],
    c_prev: wp.array2d[float],
    c: wp.array2d[float],
    dh: wp.array2d[float],
    dc: wp.array2d[float],  # gradient of c from outside of this step (may be null)
    dgates: wp.array2d[float],
    dc_prev: wp.array2d[float],  # accumulated (may be null)
):
    n, j = wp.tid()
    H = c.shape[1]
    i = _sigmoid(gx[n, j] + gh[n, j])
    f = _sigmoid(gx[n, H + j] + gh[n, H + j])
    g = wp.tanh(gx[n, 2 * H + j] + gh[n, 2 * H + j])
    o = _sigmoid(gx[n, 3 * H + j] + gh[n, 3 * H + j])
    tc = wp.tanh(c[n, j])
    dhv = dh[n, j]
    dcv = dhv * o * (1.0 - tc * tc)
    if dc:
        dcv += dc[n, j]
    dgates[n, j] = dcv * g * i * (1.0 - i)
    dgates[n, H + j] = dcv * c_prev[n, j] * f * (1.0 - f)
    dgates[n, 2 * H + j] = dcv * i * (1.0 - g * g)
    dgates[n, 3 * H + j] = dhv * tc * o * (1.0 - o)
    if dc_prev:
        dc_prev[n, j] = dc_prev[n, j] + dcv * f


@wp.kernel(enable_backward=False, module="unique")
def _gru_pointwise_backward(
    gx: wp.array2d[float],
    gh: wp.array2d[float],
    h_prev: wp.array2d[float],
    dh: wp.array2d[float],
    dgx: wp.array2d[float],
    dgh: wp.array2d[float],
    dh_prev: wp.array2d[float],  # accumulated (may be null)
):
    n, j = wp.tid()
    H = h_prev.shape[1]
    r = _sigmoid(gx[n, j] + gh[n, j])
    z = _sigmoid(gx[n, H + j] + gh[n, H + j])
    hn = gh[n, 2 * H + j]
    nn = wp.tanh(gx[n, 2 * H + j] + r * hn)
    dhv = dh[n, j]
    dan = dhv * (1.0 - z) * (1.0 - nn * nn)
    dar = dan * hn * r * (1.0 - r)
    daz = dhv * (h_prev[n, j] - nn) * z * (1.0 - z)
    dgx[n, j] = dar
    dgx[n, H + j] = daz
    dgx[n, 2 * H + j] = dan
    dgh[n, j] = dar
    dgh[n, H + j] = daz
    dgh[n, 2 * H + j] = dan * r
    if dh_prev:
        dh_prev[n, j] = dh_prev[n, j] + dhv * z


@wp.kernel(enable_backward=False, module="unique")
def _rnn_pointwise_backward(h: wp.array2d[float], dh: wp.array2d[float], dgates: wp.array2d[float]):
    n, j = wp.tid()
    hv = h[n, j]
    dgates[n, j] = dh[n, j] * (1.0 - hv * hv)


@wp.kernel(enable_backward=False, module="unique")
def _previous_states_kernel(
    output: wp.array3d[float],  # (batch, T, D * H) layer output
    initial: wp.array2d[float],  # (batch, H) initial state
    offset: int,  # first feature of this direction
    reverse: int,
    previous: wp.array3d[float],  # (batch, T, H): the state before the step of each time
):
    n, t, j = wp.tid()
    T = output.shape[1]
    if reverse != 0:
        if t == T - 1:
            previous[n, t, j] = initial[n, j]
        else:
            previous[n, t, j] = output[n, t + 1, offset + j]
    else:
        if t == 0:
            previous[n, t, j] = initial[n, j]
        else:
            previous[n, t, j] = output[n, t - 1, offset + j]


COLSUM_ROWS = 64


@wp.kernel(enable_backward=False, module="unique")
def _colsum_kernel(x: wp.array2d[float], out: wp.array1d[float], out2: wp.array1d[float]):
    chunk, j = wp.tid()
    start = chunk * COLSUM_ROWS
    end = wp.min(start + COLSUM_ROWS, x.shape[0])
    s = float(0.0)
    for i in range(start, end):
        s += x[i, j]
    if out:
        wp.atomic_add(out, j, s)
    if out2:
        wp.atomic_add(out2, j, s)


def _colsum(x: wp.array, out: wp.array | None, out2: wp.array | None = None) -> None:
    """Add the column sums of ``x`` to ``out`` (and ``out2``)."""
    rows, cols = x.shape
    wp.launch(
        _colsum_kernel,
        dim=((rows + COLSUM_ROWS - 1) // COLSUM_ROWS, cols),
        inputs=[x],
        outputs=[out, out2],
        device=x.device,
        record_tape=False,
    )


def _grad(a):
    return a.grad if a is not None and a.requires_grad and a.grad is not None else None


def _layer_recorded(kind, layer_input, weights, state, cell_state, buffers, outputs, features, reverse):
    """:py:func:`layer` with a hand-written backward pass recorded on the active tape."""
    w_ih, w_hh, b_ih, b_hh = weights
    batch_size, T, input_size = layer_input.shape
    gx_all, gh_all = buffers[0], buffers[1]
    G = gx_all.shape[2]
    H = G // GATES[kind]
    device = gx_all.device
    tf32 = get_allow_tf32()
    layer_output, cells = outputs
    x_flat = contiguous(layer_input).reshape((batch_size * T, input_size))
    # forward pass (not recorded)
    _gemm_no_record(x_flat, w_ih, gx_all.reshape((batch_size * T, G)), trans_b=True, bias=_flat(b_ih), tf32=tf32)
    initial_state, initial_cell = state, cell_state
    times = list(reversed(range(T))) if reverse else list(range(T))
    for t in times:
        h_out = layer_output[:, t, features]
        c_out = cells[t] if cells is not None else None
        _gemm_no_record(state, w_hh, gh_all[t], trans_b=True, bias=_flat(b_hh), tf32=tf32)
        dim = (batch_size, H)
        launch = {"dim": dim, "device": device, "record_tape": False}
        if kind == "lstm":
            wp.launch(_lstm_pointwise, inputs=[gx_all[:, t], gh_all[t], cell_state], outputs=[h_out, c_out], **launch)
        elif kind == "gru":
            wp.launch(_gru_pointwise, inputs=[gx_all[:, t], gh_all[t], state], outputs=[h_out], **launch)
        else:
            wp.launch(_rnn_pointwise, inputs=[gx_all[:, t], gh_all[t]], outputs=[h_out], **launch)
        state, cell_state = h_out, c_out
    final = (state, cell_state)

    tape = wp._src.context.runtime.tape
    tracked = [
        a for a in (x_flat, w_ih, w_hh, b_ih, b_hh, initial_state, initial_cell, layer_output, cells)
        if a is not None and a.requires_grad and a.grad is not None
    ]
    if layer_output.grad is None or not tracked:
        return final
    # backward buffers (allocated once per input shape): gate gradients and the states before each step
    if len(buffers) == 2:
        gradient = lambda: wp.empty((batch_size, T, G), dtype=wp.float32, device=device)  # noqa: E731
        buffers.append(gradient())
        buffers.append(gradient() if kind == "gru" else buffers[2])
        buffers.append(wp.empty((batch_size, T, H), dtype=wp.float32, device=device) if T > 1 else None)
    dgx_all, dgh_all, previous = buffers[2], buffers[3], buffers[4]
    offset = features.start or 0

    def adjoint():
        dy = layer_output.grad
        dcells = cells.grad if cells is not None else None
        launch = {"dim": (batch_size, H), "device": device, "record_tape": False}
        for s in reversed(range(T)):
            t = times[s]
            first = s == 0
            t_prev = None if first else times[s - 1]
            dh = dy[:, t, features]
            dh_prev = _grad(initial_state) if first else dy[:, t_prev, features]
            if kind == "lstm":
                c_prev = initial_cell if first else cells[t_prev]
                dc_prev = _grad(initial_cell) if first else dcells[t_prev]
                wp.launch(
                    _lstm_pointwise_backward,
                    inputs=[gx_all[:, t], gh_all[t], c_prev, cells[t], dh, dcells[t] if dcells is not None else None],
                    outputs=[dgx_all[:, t], dc_prev],
                    **launch,
                )
            elif kind == "gru":
                h_prev = initial_state if first else layer_output[:, t_prev, features]
                wp.launch(
                    _gru_pointwise_backward,
                    inputs=[gx_all[:, t], gh_all[t], h_prev, dh],
                    outputs=[dgx_all[:, t], dgh_all[:, t], dh_prev],
                    **launch,
                )
            else:
                wp.launch(
                    _rnn_pointwise_backward, inputs=[layer_output[:, t, features], dh], outputs=[dgx_all[:, t]], **launch
                )
            if dh_prev is not None:
                # recurrent gradient: dh_prev += dgates_h @ W_hh
                _gemm_no_record(dgh_all[:, t], w_hh, dh_prev, beta=1.0, tf32=tf32)
        # parameter and input gradients of all the time steps at once
        dgx_flat = dgx_all.reshape((batch_size * T, G))
        dgh_flat = dgh_all.reshape((batch_size * T, G))
        if _grad(w_ih) is not None:
            _gemm_no_record(dgx_flat, x_flat, w_ih.grad, trans_a=True, beta=1.0, tf32=tf32)
        if _grad(w_hh) is not None:
            if T == 1:
                previous_flat = initial_state  # (batch, H): the only previous state
            else:
                wp.launch(
                    _previous_states_kernel,
                    dim=(batch_size, T, H),
                    inputs=[layer_output, initial_state, offset, int(reverse)],
                    outputs=[previous],
                    device=device,
                    record_tape=False,
                )
                previous_flat = previous.reshape((batch_size * T, H))
            _gemm_no_record(dgh_flat, previous_flat, w_hh.grad, trans_a=True, beta=1.0, tf32=tf32)
        db_ih, db_hh = _grad(b_ih), _grad(b_hh)
        db_ih = None if db_ih is None else db_ih.flatten()
        db_hh = None if db_hh is None else db_hh.flatten()
        if dgx_all is dgh_all and (db_ih is not None or db_hh is not None):
            _colsum(dgx_flat, db_ih, db_hh)  # same gate gradients (LSTM, RNN): one pass for both biases
        else:
            if db_ih is not None:
                _colsum(dgx_flat, db_ih)
            if db_hh is not None:
                _colsum(dgh_flat, db_hh)
        if _grad(x_flat) is not None:
            _gemm_no_record(dgx_flat, w_ih, x_flat.grad, beta=1.0, tf32=tf32)

    tape.record_func(adjoint, tracked)
    return final


def cell_module(kind: str, module, input, state, cell_state, buffers, h_out, c_out=None) -> None:
    """Evaluate a cell module (``LSTMCell``, ``GRUCell`` or ``RNNCell``) with the GEMM-based kernels.

    While recording, the cell is evaluated as a one-step layer with the hand-written backward pass.
    """
    parameters = {"weight_ih": module.weight_ih, "weight_hh": module.weight_hh}
    if module.bias_ih:
        parameters |= {"bias_ih": module.bias_ih, "bias_hh": module.bias_hh}
    if wp._src.context.runtime.tape is not None and CUSTOM_BACKWARD:
        batch_size, hidden_size = h_out.shape
        x = contiguous(input)
        layer(
            kind,
            x.reshape((batch_size, 1, x.shape[1])),
            parameters,
            state,
            cell_state,
            buffers,
            (h_out.reshape((batch_size, 1, hidden_size)), None if c_out is None else c_out.reshape((1, batch_size, hidden_size))),
            slice(0, hidden_size),
            False,
        )
        return
    weights = [parameters[n].data if n in parameters else None for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
    cell(kind, input, state, cell_state, *weights, buffers[0][:, 0], buffers[1][0], h_out, c_out)
