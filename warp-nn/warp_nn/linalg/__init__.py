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

"""Dense linear algebra for Warp arrays.

:func:`gemm` multiplies Warp arrays with cuBLASLt on CUDA devices (loaded at runtime from the ``nvidia-cublas`` wheels or
a CUDA toolkit, ``pip install warp-nn[cublas]``), with fused bias, ReLU and bias-gradient epilogues, mixed precision,
batches, ``wp.Tape`` differentiation and CUDA graph capture. It works with the released ``warp-lang`` package: the
cuBLASLt calls are made through ``ctypes`` on Warp's CUDA streams.
"""

from ._gemm import cublaslt_version, gemm, is_cublaslt_available

__all__ = ["cublaslt_version", "gemm", "is_cublaslt_available"]
