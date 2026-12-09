"""Derive fused_gemm.py from CUTLASS's CuTe DSL Ampere tensor-core GEMM example (tensorop_gemm.py):

* configurable CTA tile (bM, bN, bK) and number of pipeline stages, so the GEMM can be autotuned;
* ``swiglu=True``: a dual GEMM for SwiGLU. B holds the gate and up weights interleaved in blocks of bN / 2 columns
  ([gate block 0 | up block 0 | gate block 1 | ...]), so every CTA tile accumulates the gate and up values of the
  same bN / 2 features, and the epilogue writes silu(gate) * up, a (bM, bN / 2) tile, from registers. Gate and up
  never reach global memory. The mainloop is unchanged.
"""

import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b, count=1):
    global s
    assert s.count(a) == count, (a[:100], s.count(a))
    s = s.replace(a, b)


# (1) constructor: tile, stages, swiglu
rep(
    """        atom_layout_mnk: Tuple[int, int, int],
        is_m_major_c: bool = False,
    ):""",
    """        atom_layout_mnk: Tuple[int, int, int],
        is_m_major_c: bool = False,
        cta_tiler: Tuple[int, int, int] = None,
        num_stages: int = 4,
        swiglu: bool = False,
    ):""",
)
rep(
    """        self.num_stages = 4
        self.atom_layout_mnk = atom_layout_mnk""",
    """        if cta_tiler is not None:
            self.cta_tiler = cta_tiler
        self.num_stages = num_stages
        self.swiglu = swiglu
        self.atom_layout_mnk = atom_layout_mnk""",
)
rep(
    """        self.bM, self.bN, self.bK = self.cta_tiler
""",
    """        self.bM, self.bN, self.bK = self.cta_tiler
        # width of the output tile: half the accumulator for SwiGLU (gate and up of bN / 2 features)
        self.bN_out = self.bN // 2 if swiglu else self.bN
""",
)
# (2) host: C smem layout and grid follow the output tile
rep(
    """            (self.cta_tiler[0], self.cta_tiler[1]),
        )""",
    """            (self.cta_tiler[0], self.bN_out),
        )""",
)
rep(
    "        grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN, 1))\n\n        # Add threadblock",
    "        grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN_out, 1))\n\n        # Add threadblock",
)
# (3) epilogue gmem copy over the output tile width
rep(
    """    def _make_gmem_tiled_copy_C(self, atom_copy, dtype, major_mode, copy_bits):
        copy_elems = copy_bits // dtype.width
        shape_dim_1 = cute.size(self.bN) // copy_elems""",
    """    def _make_gmem_tiled_copy_C(self, atom_copy, dtype, major_mode, copy_bits):
        copy_elems = copy_bits // dtype.width
        shape_dim_1 = cute.size(self.bN_out) // copy_elems""",
)
# (4) kernel: grid, output tile, coordinate tile
rep(
    """        grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN, 1))
        offset_tile_x""",
    """        grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN_out, 1))
        offset_tile_x""",
)
rep(
    """            gC = cute.local_tile(
                mC[None, None, bidz],
                tiler=self.cta_tiler,
                coord=tiler_coord,
                proj=(1, 1, None),
            )""",
    """            gC = cute.local_tile(
                mC[None, None, bidz],
                tiler=(self.bM, self.bN_out, self.bK),
                coord=tiler_coord,
                proj=(1, 1, None),
            )""",
)
rep(
    """            ceilM, ceilN, _ = cute.ceil_div(mC.shape, (self.bM, self.bN, 1))
            mcC = cute.make_identity_tensor(
                (
                    cute.size(ceilM) * self.cta_tiler[0],
                    cute.size(ceilN) * self.cta_tiler[1],
                    1,
                )
            )
            cC = cute.local_tile(
                mcC[None, None, bidz],
                tiler=self.cta_tiler,""",
    """            ceilM, ceilN, _ = cute.ceil_div(mC.shape, (self.bM, self.bN_out, 1))
            mcC = cute.make_identity_tensor(
                (
                    cute.size(ceilM) * self.cta_tiler[0],
                    cute.size(ceilN) * self.bN_out,
                    1,
                )
            )
            cC = cute.local_tile(
                mcC[None, None, bidz],
                tiler=(self.bM, self.bN_out, self.bK),""",
)
# (5) the accumulator covers the full bN tile
rep(
    """            tCrC = tiled_mma.make_fragment_C(tCgC)""",
    """            if cutlass.const_expr(self.swiglu):
                tCrC = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((self.bM, self.bN)))
            else:
                tCrC = tiled_mma.make_fragment_C(tCgC)""",
)
# (6) SwiGLU epilogue: gate and up of a feature sit in N-modes n and n + half of the accumulator
rep(
    """            tCrD = cute.make_fragment_like(tCrC, self.c_dtype)
            tCrD[None] = epilogue_op(tCrC.load()).to(self.c_dtype)

            # Copy results of D back to shared memory
            cute.autovec_copy(tCrD, tCsC)""",
    """            if cutlass.const_expr(self.swiglu):
                tCrD = cute.make_fragment_like(tCsC, self.c_dtype)
                half_n = cute.size(tCrC, mode=[2]) // 2
                for n in cutlass.range_constexpr(half_n):
                    g = tCrC[None, None, n].load()
                    u = tCrC[None, None, n + half_n].load()
                    tCrD[None, None, n].store(
                        (g / (1.0 + cute.math.exp(-g, fastmath=True)) * u).to(self.c_dtype)
                    )
            else:
                tCrD = cute.make_fragment_like(tCrC, self.c_dtype)
                tCrD[None] = epilogue_op(tCrC.load()).to(self.c_dtype)

            # Copy results of D back to shared memory
            cute.autovec_copy(tCrD, tCsC)""",
)
# (7) C tiles narrower than 128 columns: a plain (unswizzled) shared memory layout; the example's swizzled layout
# makes the register -> shared memory copy fail for them
rep(
    """        layout = cute.tile_to_shape(
            layout_atom,
            smem_tiler,
            (0, 1),
        )
        return layout""",
    """        if major_mode == utils.LayoutEnum.ROW_MAJOR and major_mode_size < 128:
            return cute.tile_to_shape(layout_atom_outer, smem_tiler, (0, 1))
        layout = cute.tile_to_shape(
            layout_atom,
            smem_tiler,
            (0, 1),
        )
        return layout""",
)
rep("        sC_layout: cute.ComposedLayout,", "        sC_layout: cute.Layout | cute.ComposedLayout,")
open(dst, "w").write(s)
print("wrote", dst)
