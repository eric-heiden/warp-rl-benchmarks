# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""cuBLASLt through ``ctypes``, for :func:`warp_nn.linalg.gemm`.

cuBLASLt is found and loaded at runtime from the ``nvidia-cublas`` wheels, a CUDA toolkit or the system library path,
newest version first, so neither Warp nor Warp NN links against it. A *plan* holds the matmul descriptor, the matrix
layouts and the chosen algorithm of one problem (shape, leading dimensions, batch, data types, epilogue, pointer
alignment); plans are cached, and their heuristic candidates are timed on the first call outside a CUDA graph capture.
A call enqueues one ``cublasLtMatmul`` on the given CUDA stream, which Warp's graph capture records like any kernel.
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import sys
import threading

import warp as wp

# cudaDataType_t
CUDA_R_32F, CUDA_R_64F, CUDA_R_16F, CUDA_R_16BF = 0, 1, 2, 14
# cublasComputeType_t
COMPUTE_32F, COMPUTE_32F_FAST_TF32, COMPUTE_64F = 68, 77, 70
# cublasLtEpilogue_t
EPILOGUE_DEFAULT, EPILOGUE_RELU, EPILOGUE_BIAS, EPILOGUE_RELU_BIAS, EPILOGUE_BGRADA = 1, 2, 4, 6, 256
# cublasLtMatmulDescAttributes_t
_DESC_TRANSA, _DESC_TRANSB, _DESC_EPILOGUE, _DESC_BIAS_POINTER, _DESC_BIAS_DATA_TYPE = 3, 4, 7, 8, 26
# cublasLtMatrixLayoutAttribute_t
_LAYOUT_BATCH_COUNT, _LAYOUT_STRIDED_BATCH_OFFSET = 5, 6
# cublasLtMatmulPreferenceAttributes_t
_PREF_MAX_WORKSPACE_BYTES = 1
_PREF_MIN_ALIGNMENT_BYTES = (5, 6, 7, 8)  # A, B, C, D
_OP_N, _OP_T = 0, 1

WORKSPACE_BYTES = 32 << 20
MAX_CANDIDATES = 16

# cuBLASLt file names per CUDA major version: (Linux soname, Windows DLL)
_LIB_NAMES = {13: ("libcublasLt.so.13", "cublasLt64_13.dll"), 12: ("libcublasLt.so.12", "cublasLt64_12.dll")}
# Lowest compute capability each cuBLASLt major version supports (CUDA 13 dropped Maxwell, Pascal and Volta).
_MIN_ARCH = {13: 75, 12: 50}

INSTALL_HINT = (
    "install the cuBLAS wheel matching Warp's CUDA version (pip install warp-nn[cublas] for CUDA 13 or "
    "warp-nn[cublas-cu12]), or set WARP_CUBLASLT_PATH to the cuBLASLt library"
)


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _HeuristicResult(ctypes.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


# -- finding the library --------------------------------------------------------------------------------------------


def _parse_version(text):
    """Leading dotted version number in ``text`` as a tuple of ints, e.g. ``"12.9.1.4"`` -> ``(12, 9, 1, 4)``."""
    out = []
    for part in text.split("."):
        digits = ""
        for ch in part:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        out.append(int(digits))
        if len(digits) != len(part):
            break
    return tuple(out)


def _wheel_versions(site_dir):
    """Map library paths shipped by ``nvidia-cublas*`` wheels installed in ``site_dir`` to the wheel version."""
    versions = {}
    for dist in glob.glob(os.path.join(site_dir, "nvidia_cublas*.dist-info")):
        version = _parse_version(os.path.basename(dist).split("-", 1)[-1])
        try:
            with open(os.path.join(dist, "RECORD"), encoding="utf-8") as f:
                for line in f:
                    rel = line.split(",", 1)[0]
                    if "ublasLt" in rel:
                        versions[os.path.normcase(os.path.realpath(os.path.join(site_dir, rel)))] = version
        except OSError:
            continue
    return versions


def _toolkit_version(root):
    """cuBLAS version of the CUDA toolkit at ``root`` from its ``version.json``, or the CUDA version in its name."""
    try:
        with open(os.path.join(root, "version.json"), encoding="utf-8") as f:
            info = json.load(f)
        return _parse_version(info.get("libcublas", info.get("cuda", {})).get("version", ""))
    except (OSError, ValueError, AttributeError):
        pass
    name = os.path.basename(os.path.normpath(root)).lower()
    for prefix in ("cuda-", "v"):
        if name.startswith(prefix):
            return _parse_version(name[len(prefix) :])
    return ()


def find_libraries(site_dirs, toolkit_roots, system_dirs):
    """``[(version, path), ...]`` of every cuBLASLt library found, newest first, without loading any."""
    found = {}

    def add(path, version):
        real = os.path.normcase(os.path.realpath(path))
        if os.path.isfile(real):
            version = max(version, _parse_version(os.path.basename(real).partition(".so.")[2]))
            if version > found.get(real, (None, ()))[1]:
                found[real] = (path, version)

    for major, (so, dll) in _LIB_NAMES.items():
        for base in site_dirs:
            wheel = _wheel_versions(base)
            for pattern in (
                f"nvidia/cu{major}/lib/{so}",
                f"nvidia/cublas/lib/{so}",
                f"nvidia/cu{major}/bin/{dll}",
                f"nvidia/cu{major}/bin/*/{dll}",
                f"nvidia/cublas/bin/{dll}",
            ):
                for path in glob.glob(os.path.join(base, pattern)):
                    add(path, wheel.get(os.path.normcase(os.path.realpath(path)), (major,)))
        for root in toolkit_roots:
            version = _toolkit_version(root)
            if version[:1] != (major,):
                version = (major,)
            for sub in ("lib64", "lib", os.path.join("targets", "*", "lib"), "bin", os.path.join("bin", "x64")):
                for name in (so, dll):
                    for path in glob.glob(os.path.join(root, sub, name)):
                        add(path, version)
        for d in system_dirs:
            for path in glob.glob(os.path.join(d, so)):
                add(path, (major,))
    return sorted(((v, p) for p, v in found.values()), key=lambda vp: vp[0], reverse=True)


def _search_dirs():
    site_dirs = [p for p in sys.path if p and os.path.isdir(p)]
    roots = [os.environ[v] for v in ("WARP_CUDA_PATH", "CUDA_HOME", "CUDA_PATH") if os.environ.get(v)]
    system_dirs = []
    if sys.platform == "win32":
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        roots += glob.glob(os.path.join(pf, "NVIDIA GPU Computing Toolkit", "CUDA", "v*"))
    elif sys.platform.startswith("linux"):
        roots += glob.glob("/usr/local/cuda*") + glob.glob("/opt/cuda*")
        system_dirs += [*glob.glob("/usr/lib/*-linux-gnu"), "/usr/lib64", "/usr/lib"]
    return site_dirs, roots, system_dirs


def _supported_majors():
    """cuBLASLt major versions that the CUDA driver and every CUDA device of this process can use."""
    driver = wp.get_cuda_driver_version()[0] if wp.is_cuda_available() else 0  # (major, minor)
    archs = [wp.get_device(d).arch for d in wp.get_cuda_devices()]
    return [m for m in _LIB_NAMES if driver >= m and all(a >= _MIN_ARCH[m] for a in archs)]


def _candidates():
    """Libraries to try, in order: ``WARP_CUBLASLT_PATH``, every one found (newest first, usable majors only), then
    the plain names for the system loader."""
    env = os.environ.get("WARP_CUBLASLT_PATH")
    if env:
        yield env
    majors = _supported_majors()
    for version, path in find_libraries(*_search_dirs()):
        if version[0] in majors:
            yield path
    for major in majors:
        yield from _LIB_NAMES[major]


# -- the library --------------------------------------------------------------------------------------------------


class _Library:
    def __init__(self, path):
        if sys.platform == "win32" and os.path.dirname(path):
            os.add_dll_directory(os.path.dirname(os.path.abspath(path)))
        self.lib = lib = ctypes.CDLL(path)
        self.path = path
        vp, sz, i32, i64, u64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64
        sig = {
            "cublasLtGetVersion": (sz, []),
            "cublasLtCreate": (ctypes.c_int, [ctypes.POINTER(vp)]),
            "cublasLtMatmulDescCreate": (ctypes.c_int, [ctypes.POINTER(vp), ctypes.c_int, ctypes.c_int]),
            "cublasLtMatmulDescDestroy": (ctypes.c_int, [vp]),
            "cublasLtMatmulDescSetAttribute": (ctypes.c_int, [vp, ctypes.c_int, vp, sz]),
            "cublasLtMatrixLayoutCreate": (ctypes.c_int, [ctypes.POINTER(vp), ctypes.c_int, u64, u64, i64]),
            "cublasLtMatrixLayoutDestroy": (ctypes.c_int, [vp]),
            "cublasLtMatrixLayoutSetAttribute": (ctypes.c_int, [vp, ctypes.c_int, vp, sz]),
            "cublasLtMatmulPreferenceCreate": (ctypes.c_int, [ctypes.POINTER(vp)]),
            "cublasLtMatmulPreferenceDestroy": (ctypes.c_int, [vp]),
            "cublasLtMatmulPreferenceSetAttribute": (ctypes.c_int, [vp, ctypes.c_int, vp, sz]),
            "cublasLtMatmulAlgoGetHeuristic": (
                ctypes.c_int,
                [vp, vp, vp, vp, vp, vp, vp, i32, ctypes.POINTER(_HeuristicResult), ctypes.POINTER(i32)],
            ),
            "cublasLtMatmul": (
                ctypes.c_int,
                [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ctypes.POINTER(_Algo), vp, sz, vp],
            ),
        }
        for name, (restype, argtypes) in sig.items():
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = restype, argtypes
        self.version = int(lib.cublasLtGetVersion())

    def check(self, status, what):
        if status == _STATUS_NOT_SUPPORTED:
            raise Unsupported(f"cuBLASLt does not support this problem ({what})")
        if status != 0:
            raise RuntimeError(f"cuBLASLt error {status} in {what}")


_STATUS_NOT_SUPPORTED = 15


class Unsupported(RuntimeError):
    """cuBLASLt has no algorithm for a problem (e.g. BF16 operands with an FP32 output of leading dimension 1)."""


_lock = threading.Lock()
_state = {"lib": None, "tried": False, "error": None}
_devices: dict = {}  # device alias -> (handle, workspace array)
_plans: dict = {}
_unsupported: set = set()  # problems cuBLASLt has no algorithm for


def library():
    """The loaded cuBLASLt (loading it on the first call), or ``None`` if none can be loaded."""
    with _lock:
        if not _state["tried"]:
            _state["tried"] = True
            if os.environ.get("WARP_CUBLASLT_PATH", "").lower() in ("none", "0", "off"):
                _state["error"] = "disabled by WARP_CUBLASLT_PATH"
            else:
                for cand in _candidates():
                    try:
                        _state["lib"] = _Library(cand)
                        break
                    except (OSError, AttributeError):
                        continue
                else:
                    _state["error"] = INSTALL_HINT
        return _state["lib"]


def _device_state(lib, device):
    state = _devices.get(device.alias)
    if state is None:
        handle = ctypes.c_void_p()
        with wp.ScopedDevice(device):
            lib.check(lib.lib.cublasLtCreate(ctypes.byref(handle)), "cublasLtCreate")
        workspace = wp.empty(WORKSPACE_BYTES, dtype=wp.uint8, device=device)
        state = _devices[device.alias] = (handle, workspace)
    return state


def prepare(device):
    """Create the cuBLASLt handle and workspace of ``device`` (not allowed during a graph capture)."""
    lib = library()
    if lib is not None:
        _device_state(lib, device)


class Plan:
    """Descriptor, layouts and algorithm of one row-major GEMM ``C = alpha op(A) op(B) (+ bias) + beta C``.

    cuBLASLt is column-major: the plan computes ``C^T = op(B)^T op(A)^T``, i.e. its "A" is our B and its "B" our A.
    """

    def __init__(self, lib, device, key):
        (ab_type, c_type, compute, scale, trans_a, trans_b, m, n, k, lda, ldb, ldc, batch, sa, sb, sc, epilogue,
         bias_type, align, autotune) = key
        self.lib, self.device = lib, device
        self.handle, self.workspace = _device_state(lib, device)
        self.scale_f64 = scale == CUDA_R_64F
        self.uses_bias = epilogue in (EPILOGUE_BIAS, EPILOGUE_RELU_BIAS, EPILOGUE_BGRADA)
        L = lib.lib
        vp = ctypes.c_void_p
        self.desc = vp()
        lib.check(L.cublasLtMatmulDescCreate(ctypes.byref(self.desc), compute, scale), "MatmulDescCreate")
        for attr, value in (
            (_DESC_TRANSA, _OP_T if trans_b else _OP_N),
            (_DESC_TRANSB, _OP_T if trans_a else _OP_N),
        ):
            v = ctypes.c_int32(value)
            lib.check(L.cublasLtMatmulDescSetAttribute(self.desc, attr, ctypes.byref(v), 4), "DescSetAttribute")
        if epilogue != EPILOGUE_DEFAULT:
            v = ctypes.c_int32(epilogue)
            lib.check(L.cublasLtMatmulDescSetAttribute(self.desc, _DESC_EPILOGUE, ctypes.byref(v), 4), "EPILOGUE")
        if self.uses_bias:
            v = ctypes.c_int32(bias_type)
            lib.check(L.cublasLtMatmulDescSetAttribute(self.desc, _DESC_BIAS_DATA_TYPE, ctypes.byref(v), 4), "BIAS_TYPE")

        def layout(dtype, rows, cols, ld, stride):
            lay = vp()
            lib.check(L.cublasLtMatrixLayoutCreate(ctypes.byref(lay), dtype, rows, cols, ld), "LayoutCreate")
            if batch > 1:
                b, s = ctypes.c_int32(batch), ctypes.c_int64(stride)
                lib.check(L.cublasLtMatrixLayoutSetAttribute(lay, _LAYOUT_BATCH_COUNT, ctypes.byref(b), 4), "BATCH")
                lib.check(L.cublasLtMatrixLayoutSetAttribute(lay, _LAYOUT_STRIDED_BATCH_OFFSET, ctypes.byref(s), 8), "STRIDE")
            return lay

        self.la = layout(ab_type, k if trans_b else n, n if trans_b else k, ldb, sb)  # our B
        self.lb = layout(ab_type, m if trans_a else k, k if trans_a else m, lda, sa)  # our A
        self.lc = layout(c_type, n, m, ldc, sc)
        pref = vp()
        lib.check(L.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "PreferenceCreate")
        ws = ctypes.c_size_t(WORKSPACE_BYTES)
        L.cublasLtMatmulPreferenceSetAttribute(pref, _PREF_MAX_WORKSPACE_BYTES, ctypes.byref(ws), 8)
        al = ctypes.c_uint32(align)
        for attr in _PREF_MIN_ALIGNMENT_BYTES:  # only algorithms valid for the operands' actual alignment
            L.cublasLtMatmulPreferenceSetAttribute(pref, attr, ctypes.byref(al), 4)
        results = (_HeuristicResult * MAX_CANDIDATES)()
        found = ctypes.c_int32(0)
        with wp.ScopedDevice(device):
            status = L.cublasLtMatmulAlgoGetHeuristic(
                self.handle, self.desc, self.la, self.lb, self.lc, self.lc, pref, MAX_CANDIDATES, results,
                ctypes.byref(found),
            )
        L.cublasLtMatmulPreferenceDestroy(pref)
        lib.check(status, "AlgoGetHeuristic")
        if found.value < 1:
            raise Unsupported(f"cuBLASLt found no algorithm for M={m} N={n} K={k}")
        self.algos = [results[i].algo for i in range(found.value)]
        self.algo = self.algos[0]
        self.tuned = not (autotune > 1 and found.value > 1)
        self.algos = self.algos[: max(autotune, 1)]

    def _matmul(self, algo, a, b, c, bias, alpha, beta, stream):
        L = self.lib.lib
        if self.uses_bias:
            p = ctypes.c_void_p(bias)
            L.cublasLtMatmulDescSetAttribute(self.desc, _DESC_BIAS_POINTER, ctypes.byref(p), ctypes.sizeof(p))
        if self.scale_f64:
            al, be = ctypes.c_double(alpha), ctypes.c_double(beta)
        else:
            al, be = ctypes.c_float(alpha), ctypes.c_float(beta)
        return L.cublasLtMatmul(
            self.handle, self.desc, ctypes.byref(al), b, self.la, a, self.lb, ctypes.byref(be), c, self.lc, c,
            self.lc, ctypes.byref(algo), self.workspace.ptr, WORKSPACE_BYTES, stream,
        )

    def run(self, a, b, c, bias, alpha, beta, stream):
        """Enqueue the GEMM on ``stream`` (a ``wp.Stream``); time the candidates first if not done yet."""
        handle = stream.cuda_stream
        with wp.ScopedDevice(self.device):
            if not self.tuned and beta == 0.0 and not self.device.is_capturing:
                best, best_algo = None, self.algo
                start, end = wp.Event(self.device, enable_timing=True), wp.Event(self.device, enable_timing=True)
                for algo in self.algos:
                    if any(self._matmul(algo, a, b, c, bias, alpha, beta, handle) != 0 for _ in range(2)):
                        continue  # warm-up; an algorithm may reject the problem at run time
                    wp.record_event(start, stream)
                    for _ in range(5):
                        self._matmul(algo, a, b, c, bias, alpha, beta, handle)
                    wp.record_event(end, stream)
                    ms = wp.get_event_elapsed_time(start, end)
                    if best is None or ms < best:
                        best, best_algo = ms, algo
                self.algo, self.tuned = best_algo, True
            self.lib.check(self._matmul(self.algo, a, b, c, bias, alpha, beta, handle), "cublasLtMatmul")


def plan(device, key):
    """The cached plan of ``key`` on ``device``."""
    lib = library()
    full = (device.alias, *key)
    p = _plans.get(full)
    if p is None:
        if full in _unsupported:
            raise Unsupported("cuBLASLt does not support this problem")
        if device.is_capturing:
            raise RuntimeError(
                "gemm() needs a cuBLASLt plan for a new problem during a CUDA graph capture; call it once with the "
                "same arrays before capturing"
            )
        try:
            p = _plans[full] = Plan(lib, device, key)
        except Unsupported:
            _unsupported.add(full)
            raise
    return p
