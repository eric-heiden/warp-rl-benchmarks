# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Exact references for sampled output entries: each dot product of FP64 values is computed with error-free
transformations (Veltkamp splitting, so that every product is an exact sum of two doubles) and ``math.fsum``, which
rounds the exact sum once. Error measures are relative to ``(|A| |B|)_ij``, the scale on which floating-point GEMM
error bounds are stated, and to ``|C_ij|``."""

from __future__ import annotations

import math

import numpy as np

_SPLIT = 134217729.0  # 2^27 + 1


def _split(x: np.ndarray):
    t = _SPLIT * x
    hi = t - (t - x)
    return hi, x - hi


def _two_prod(a: np.ndarray, b: np.ndarray):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def sample_indices(m: int, n: int, count: int = 256, seed: int = 0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, m, count), rng.integers(0, n, count)


def exact_entries(a: np.ndarray, b: np.ndarray, rows, cols):
    """Correctly rounded ``(A B)[rows, cols]`` and ``(|A| |B|)[rows, cols]`` for FP64 ``a`` (m, k) and ``b`` (k, n)."""
    exact = np.empty(len(rows))
    scale = np.empty(len(rows))
    for t, (i, j) in enumerate(zip(rows, cols, strict=True)):
        x, y = a[i].astype(np.float64), b[:, j].astype(np.float64)
        p, e = _two_prod(x, y)
        exact[t] = math.fsum(np.concatenate((p, e)))
        scale[t] = math.fsum(np.abs(p))
    return exact, scale


def errors(c: np.ndarray, exact: np.ndarray, scale: np.ndarray, rows, cols) -> dict:
    """Max and median of ``|C - exact| / (|A||B|)`` and of ``|C - exact| / |exact|`` over the sampled entries."""
    got = c[rows, cols].astype(np.float64)
    diff = np.abs(got - exact)
    rel_scale = diff / np.maximum(scale, np.finfo(np.float64).tiny)
    rel = diff / np.maximum(np.abs(exact), np.finfo(np.float64).tiny)
    finite = bool(np.isfinite(got).all())
    return {
        "err_scaled_max": float(rel_scale.max()) if finite else float("inf"),
        "err_scaled_med": float(np.median(rel_scale)) if finite else float("inf"),
        "err_rel_med": float(np.median(rel)) if finite else float("inf"),
    }
