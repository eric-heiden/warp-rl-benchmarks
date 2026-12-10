# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Fetch three CuTe DSL GEMM examples of NVIDIA CUTLASS v4.9.0 (BSD-3-Clause) into ``gemmbench/_cutlass`` and make
the CTA tile and pipeline depth of the Ampere tensor-core GEMM constructor arguments (the example fixes them to
128 x 128 x 32 and 4 stages). Not redistributed here: run this once per checkout.

    python fetch_cutlass.py [<local cutlass checkout>]
"""

from __future__ import annotations

import pathlib
import sys
import urllib.request

TAG = "v4.9.0"
FILES = {
    "tensorop_gemm.py": "examples/python/CuTeDSL/cute/ampere/kernel/dense_gemm/tensorop_gemm.py",
    "sgemm.py": "examples/python/CuTeDSL/cute/ampere/kernel/dense_gemm/sgemm.py",
    "sm120_gemm.py": "examples/python/CuTeDSL/cute/blackwell_geforce/kernel/dense_gemm/dense_gemm.py",
}
OUT = pathlib.Path(__file__).parent / "gemmbench" / "_cutlass"


def patch_tensorop(s: str) -> str:
    def sub(a, b):
        nonlocal s
        assert s.count(a) == 1, a
        s = s.replace(a, b)

    sub(
        "        is_m_major_c: bool = False,\n    ):",
        "        is_m_major_c: bool = False,\n        cta_tiler=None,\n        num_stages: int = 4,\n    ):",
    )
    sub(
        "        self.cta_tiler = (\n            self._CTA_TILER_FP8 if self.is_fp8 else self._CTA_TILER_FP16_BF16\n        )\n        self.num_stages = 4",
        "        self.cta_tiler = tuple(cta_tiler) if cta_tiler else (\n            self._CTA_TILER_FP8 if self.is_fp8 else self._CTA_TILER_FP16_BF16\n        )\n        self.num_stages = num_stages",
    )
    # C tiles narrower than 128 columns: a plain (unswizzled) shared-memory layout for C; with the example's swizzled
    # layout, the register -> shared memory copy of the epilogue fails to compile for them
    sub(
        "        layout = cute.tile_to_shape(\n            layout_atom,\n            smem_tiler,\n            (0, 1),\n        )\n        return layout",
        "        if major_mode == utils.LayoutEnum.ROW_MAJOR and major_mode_size < 128:\n            return cute.tile_to_shape(layout_atom_outer, smem_tiler, (0, 1))\n        layout = cute.tile_to_shape(\n            layout_atom,\n            smem_tiler,\n            (0, 1),\n        )\n        return layout",
    )
    sub("        sC_layout: cute.ComposedLayout,", "        sC_layout: cute.Layout | cute.ComposedLayout,")
    return s


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "__init__.py").write_text(f'"""CuTe DSL examples of NVIDIA CUTLASS {TAG} (BSD-3-Clause), fetched by fetch_cutlass.py."""\n')
    local = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    for name, path in FILES.items():
        if local is not None:
            text = (local / path).read_text(encoding="utf-8")
        else:
            url = f"https://raw.githubusercontent.com/NVIDIA/cutlass/{TAG}/{path}"
            text = urllib.request.urlopen(url, timeout=60).read().decode("utf-8")
        if name == "tensorop_gemm.py":
            text = patch_tensorop(text)
        (OUT / name).write_text(text, encoding="utf-8")
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
