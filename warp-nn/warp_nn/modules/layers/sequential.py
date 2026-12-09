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

import os
from typing import Any

import warp as wp

from warp_nn.modules.module import Module


class Sequential(Module):
    def __init__(self, *args):
        """Apply callable modules (e.g. layers, activation functions, etc.) connected in a cascading sequence.

        :param args: Callable modules to apply in sequence (in the order they are passed to the class constructor).
        """
        super().__init__()
        # register modules
        modules = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
        for i, module in enumerate(modules):
            if not isinstance(module, Module):
                raise ValueError(f"Item at index {i} (of type {type(module).__name__}) is not a Module subclass")
            self.register_module(str(i), module)

    def __len__(self) -> int:
        """Get the number of modules in the sequential container.

        :return: The number of registered modules.
        """
        return len(self.modules())

    def __call__(self, input: Any) -> Any:
        """Forward pass of the sequential container.

        :param input: The input to the first module in the container.
        :return: The output of the last module in the container.
        """
        fused = self._fused_plan(input)
        if fused is not None:
            shape = (input.shape[0], fused.sizes[-1])
            output = self.cache.get(
                ("fused", shape), lambda: wp.empty(shape, dtype=wp.float32, device=self.device, requires_grad=self.requires_grad)
            )
            return fused(input, output)
        for module in self.modules():
            input = module(input)
        return input

    def _fused_plan(self, input: Any):
        """Return the fused evaluator of this container if it is a small MLP (see ``fused_mlp``), else ``None``."""
        if not isinstance(input, wp.array) or input.ndim != 2 or input.dtype != wp.float32:
            return None
        if wp._src.context.runtime is not None and wp._src.context.runtime.tape is not None:
            return None  # recording gradients: use the differentiable per-module kernels
        plan = getattr(self, "_fused", False)
        if plan is False:
            plan = None
            if os.environ.get("WARP_NN_FUSE_MLP", "1") != "0":
                from warp_nn.modules.layers.fused_mlp import FusedMLP, plan_fusion  # noqa: PLC0415

                parts = plan_fusion(self.modules())
                if parts is not None and parts[0][0].in_features == input.shape[1]:
                    plan = FusedMLP(*parts)
            object.__setattr__(self, "_fused", plan)
        return plan
