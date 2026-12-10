# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Prose of the GEMM backend report (HTML fragments keyed by the template's placeholders)."""

TEXT = {
    "LEDE": (
        "Should <code>warp_nn.linalg.gemm</code> switch between cuBLASLt and CUTLASS, and should it emulate FP64 on "
        "integer tensor cores? Both were measured on four GPUs: every GEMM of RL-sized linear layers in BF16, FP16 and "
        "FP32 with each library's best kernel, and large FP64 products with native DGEMM, cuBLAS's fixed-point "
        "emulation and the Ozaki scheme II of arXiv:2609.37693, each checked against exact results."
    ),
    "RECS": """
<li><b>Keep cuBLASLt with autotuning as the default for every precision.</b> Autotuning over cuBLASLt's own
candidates already saves {AUTOTUNE_RANGE} of total GEMM time against its top heuristic, and <code>autotune=8</code>
covers every candidate cuBLASLt offered. CUTLASS is not faster on small networks: on problems under 2·10⁸ FLOP it took
{SMALL_RANGE} the time of autotuned cuBLASLt on every GPU.</li>
<li><b>Do not add CUTLASS by default.</b> It wins only on large forward and input-gradient GEMMs on some GPUs
(the Blackwell partition in BF16/FP16, the L40 in FP16), where it would save {RULE_RANGE} of total GEMM time, and
it loses everywhere on weight gradients ({DW_RANGE} slower, no split-K in the CuTe DSL example kernels). If those
GPUs matter, add CUTLASS as an extra autotuning candidate behind the rule M·N·K ≥ 2³¹ and not a weight gradient,
which recovers almost all of the attainable gain, as an optional dependency (<code>nvidia-cutlass-dsl</code>, about
0.6 s of JIT compile per tile configuration on first use).</li>
<li><b>Route FP64 GEMMs through cuBLASLt's fixed-point emulation with the automatic strategy.</b>
<code>CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT</code> with <code>CUBLAS_EMULATION_STRATEGY_PERFORMANT</code> and dynamic
mantissa control reached native-FP64 accuracy in every case and was never slower than native DGEMM: {PERF_NORMAL} faster
for n ≥ 1,024 on normal inputs and {PERF_WIDE} on wide-range inputs for n ≥ 4,096. It needs a workspace sized to the
problem (hundreds of MB): with 64 MB it silently runs native DGEMM.</li>
<li><b>Do not ship the Ozaki-II implementation now.</b> It is correct and fast ({OZAKI_RANGE} over native at FP64
accuracy for n ≥ 4,096) but cuBLAS's emulation is on or near the Pareto front almost everywhere and costs one
compute-type flag. Ozaki-II's case is the FP8/FP4 variants of the paper on Blackwell tensor cores, which these GPUs
were not used to test.</li>
<li><b>Expose precision as a choice, not a backend.</b> FP16 has 10× lower error than BF16 at the same speed for
normalized data, TF32 halves FP32 time at about 10⁻⁴ relative error, and BF16×9 emulation brings nothing on these
GPUs. A <code>precision=</code> argument (fp32, tf32, bf16, fp16, fp64-auto) maps directly onto cuBLASLt compute types.</li>
""",
    "MACHINE_NOTE": (
        "All Linux machines ran Ubuntu with driver 595 and the same Python environment (warp-lang 1.20.0, cuBLAS 13.11 "
        "from the <code>nvidia-cublas</code> wheel, CUTLASS CuTe DSL 4.9.0, PyTorch for references and graph capture); the "
        "RTX 4090 ran natively on Windows 11. The RTX 4090 drives a desktop and the RTX PRO 6000 is a quarter-GPU MIG slice "
        "(1g.24gb) on a shared server. The L4 is shared with other users: its RL results come from runs in which no other "
        "process used the GPU (checked before and after every problem), and two earlier passes that overlapped with other "
        "jobs were discarded."
    ),
    "RL_TEXT": """
<p>RL networks are small: a policy or critic layer multiplies a few thousand to 65,536 rows by matrices of 64 to 1,024
columns, in the forward pass, the input gradient and the weight gradient. The hypothesis was that CUTLASS's simpler
kernels would beat cuBLASLt's dispatch on such small problems. The comparison uses cuBLASLt's top heuristic algorithm
and the best of all its candidates (what <code>linalg.gemm</code> runs after autotuning) against the best of nine
tile configurations of CUTLASS's tensor-core GEMM (CuTe DSL, from 32×32 to 128×256 tiles, compiled once per tile and
reused for every shape), and for FP32 against four tile configurations of CUTLASS's SIMT SGEMM. On the RTX PRO 6000
the sm_120 TMA kernel was tried as well.</p>
""",
    "RL_TEXT2": """
<p><b>Small problems.</b> The hypothesis does not hold: below 2·10⁸ FLOP, CUTLASS took {SMALL_RANGE} the time of
autotuned cuBLASLt. Small problems are bound by launch latency and by how few tiles fill the GPU, and cuBLASLt has
small-tile and split-K kernels for exactly that case, while the example kernels have neither.</p>
<p><b>Weight gradients.</b> dW = Xᵀ dY reduces over all M rows into a small K × N output. cuBLASLt splits that reduction
across thread blocks; the CUTLASS kernels do not and took {DW_RANGE} as long.</p>
<p><b>Large forward and input-gradient GEMMs.</b> This is the only place CUTLASS wins, and only on some GPUs: on the RTX
PRO 6000 partition, 65,536 × 512 × 512 in BF16 took 418 µs in CUTLASS against 730 µs in cuBLASLt, whose candidates for
sm_120 are weak at these shapes, and on the L40 FP16 GEMMs of 1024-wide layers gained about 10%. On the RTX 4090 and
for every FP32 problem, CUTLASS saves under 1% of total time.</p>
<p><b>sm_120 kernel.</b> The Blackwell example kernel (TMA, warp-specialized) gave wrong results when one compiled kernel
served several shapes; compiled per shape it was correct and {SM120_TEXT}</p>
""",
    "PREC_TEXT": """
<p>Choosing the precision matters far more than choosing the library. On one 1024 → 1024 layer over 16,384 rows, the
16-bit GEMMs run 3.7–6× faster than FP32, TF32 runs about 2× faster at a relative error near 10⁻⁴, and FP16 has 10×
lower error than BF16 at the same speed (three more mantissa bits; BF16's extra range is not needed for normalized
activations). cuBLAS's BF16×9 emulation of FP32 reproduces FP32's error at FP32's speed on these GPUs. CUTLASS points
sit on top of cuBLASLt's or slightly to their right.</p>
""",
    "FP64_TEXT": """
<p>These four GPUs run FP64 at 1/64 of the FP32 rate, while their INT8 tensor cores deliver several hundred times their FP64
throughput. Emulating FP64 with exact integer GEMMs therefore pays off once the problem is large enough to hide the
conversion work. Three methods were measured on square products from n = 512 to 16,384:</p>
<ul class="plain">
<li><b>Native</b> DGEMM through cuBLASLt.</li>
<li><b>cuBLAS fixed-point emulation</b> (<code>CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT</code>, an Ozaki-scheme-I
implementation in cuBLASLt 13): fixed numbers of retained mantissa bits from 23 to 63, dynamic bits, and the automatic
strategy.</li>
<li><b>Ozaki scheme II on INT8</b> (the INT8 member of arXiv:2609.37693, as in GEMMul8), written for this study in
Warp: power-of-two scaling per row and column, balanced INT8 residues modulo 6 to 20 coprime moduli, one batched
INT8 GEMM per chunk of moduli, and Chinese-remainder reconstruction in exact 16-bit limbs held in INT32, so that only
the final conversion uses FP64.</li>
</ul>
""",
    "FP64_TEXT2": """
<p><b>The Pareto fronts are almost entirely cuBLAS's emulation.</b> Every retained-bit setting from 31 to 63 is faster than
native DGEMM from n = 512 on, and 55 bits already give lower error than native FP64 on normal inputs. Ozaki-II reaches
the front only at a few intermediate accuracies and at n = 16,384 on the L40, where 16 moduli beat 55 bits by 6%.</p>
<p><b>Wide dynamic range costs bits.</b> Fixed-point schemes scale each row and column by its largest entry, so small
entries in the same row keep fewer bits: at 2²⁰ spread within rows, even 63 retained bits stay up to two orders of
magnitude less accurate than native FP64. The dynamic and automatic modes detect this and retain more bits, reaching native accuracy at {PERF_WIDE8K}
native speed for n ≥ 8,192.</p>
<p><b>Small problems.</b> At n = 512 the automatic strategy runs {PERF_512} native speed: the conversion work is a
larger share there, and the strategy limits emulation accordingly. Smaller sizes were not measured.</p>
""",
    "DESIGN": """
<ul class="plain">
<li><b>Default path unchanged:</b> cuBLASLt plans with <code>autotune=8</code> (already the case). Make the workspace
per plan: query the heuristic with a large limit and allocate each plan's reported workspace size (bounded by free
memory), instead of the fixed 32 MB, so that emulated and split-K algorithms are not filtered out.</li>
<li><b>FP64:</b> for <code>float64</code> operands with M·N·K ≥ 2²⁷, build the plan with compute type
<code>CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT</code> and an emulation descriptor (strategy PERFORMANT, dynamic mantissa),
with <code>fp64="native"</code> to opt out and <code>fp64_bits=N</code> to trade accuracy for speed. Graph capture and
tape recording work as for any cuBLASLt plan.</li>
<li><b>CUTLASS (optional, later):</b> only as extra autotuning candidates when <code>nvidia-cutlass-dsl</code> is installed,
for M·N·K ≥ 2³¹ forward and input-gradient problems, with the kernels compiled per tile configuration on first use and
checked against cuBLASLt's result before they are admitted.</li>
<li><b>Not worth building now:</b> a size-based switch to CUTLASS for small problems (it loses there), the Ozaki-II code
path (cuBLAS's emulation covers it), BF16×9 FP32 emulation on these GPUs.</li>
</ul>
""",
    "METHOD": """
<ul class="plain">
<li>Every measurement is the median of 5 (RL) or more replays of a CUDA graph that calls the GEMM 20 times (fewer for
calls over 10 ms; single event-timed calls for native FP64 at n ≥ 8,192), after the GPU reached its boost clock, with
host overhead excluded as in a graph-captured training step.</li>
<li>RL results are admitted only if their Frobenius-norm error against the exact product is below 2·10⁻² (16-bit) or
10⁻⁵ (FP32); a first pass that checked only the error relative to |X||W| admitted an sm_120 kernel that returned zeros,
and was discarded.</li>
<li>CUTLASS means the CuTe DSL example kernels of CUTLASS 4.9.0 (Ampere tensor-core GEMM with configurable tiles,
SIMT SGEMM, sm_120 dense GEMM), not the C++ library's kernel catalog with split-K and stream-K; a hand-tuned CUTLASS
build could close the weight-gradient gap, at the cost of maintaining it. Tiles with bN &lt; bM compute wrong results in
the tensor-core example and were left out.</li>
<li>The Ozaki-II implementation is a first version: residue and reconstruction kernels are plain Warp kernels, and
the INT8 GEMMs are cuBLASLt's. GEMMul8's tuned kernels or FP8/FP4 variants would be faster.</li>
<li>On the L4, the cuBLASLt and CUTLASS halves of the RL sweep come from two separate runs on the idle GPU (the
first run's CUTLASS calls failed on a stale file); both recorded no other process on the GPU.</li>
<li>n = 16,384 FP64 problems ran only where A, B, C and the work buffers fit (the L40). The RTX PRO 6000 numbers are
for one quarter of the GPU.</li>
<li>Code, raw results and this report's generator: <code>gemm-bench/</code> in the warp-rl-benchmarks repository.</li>
</ul>
""",
}
