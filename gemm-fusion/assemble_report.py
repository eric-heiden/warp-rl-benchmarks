"""Insert the CUTLASS / cuTile study for FlashNeRD into the report (RTX 4090 section), with pointers from the cuTile /
CUTLASS section, the limits and "What carries over"."""

import json
import sys

report, tables = sys.argv[1], sys.argv[2]
t = json.load(open(tables, encoding="utf-8"))
tr = t["TRAIN"]
swiglu_now = (tr["dM_full"] - tr["dM_attn"]) + (tr["q_full"] - tr["q_attn"])
bound = swiglu_now - tr["cublaslt_bwd_gemm"]

block = f"""      <h3>Would a CUTLASS or cuTile GEMM help FlashNeRD?</h3>
      <p>The <a href="#epilogue">cuTile and CUTLASS comparison</a> ran on the Blackwell partition with single dense layers. For FlashNeRD on this GPU there are two questions: whether its GEMMs run faster in those libraries, and which fusions they make possible that cuBLASLt does not. The Blackwell CUTLASS kernel used there (TMA loads, warp specialization) does not run on compute capability 8.9. CUTLASS here is the Ampere tensor-core GEMM of the CuTe DSL examples (<code>mma.sync</code> with a 3- or 4-stage <code>cp.async</code> pipeline), autotuned over six CTA tile shapes per problem. cuTile 1.8.1 compiles for compute capability 8.9 with the CUDA 13.4 tile compiler, matching the driver. It ran natively on Windows, because loading its kernels needs the driver's PTX JIT library, which WSL does not provide; <code>wp.gemm</code> measured in both environments agreed to within 2%. cuTile tried seven tile shapes. All runs use BF16 operands with FP32 accumulation and report the best of 10 replays of a CUDA graph of 20 calls, after the GPU has reached its boost clock.</p>
    </div>
    {t["PLAIN"]}
    <div class="col">
      <p class="fignote">FlashNeRD's GEMMs at 4,096 rolling-step worlds and at a training batch of 2,048 windows of 32 frames; bold is the fastest. cuTile has no tile shape that divides K = 600.</p>
      <p>CUTLASS ties cuBLASLt on the forward and input-gradient GEMMs (0.97–1.06×). The weight gradients reduce over 65,536 rows into small outputs. cuBLASLt splits that reduction along K across thread blocks; the example kernel does not, and takes 1.27–1.33 times as long. Running every GEMM of a training step through it would add {tr["cutlass_all_delta"]:.1f} ms per step ({100 * tr["cutlass_all_delta"] / tr["step"]:.0f}%). cuTile takes 1.3–1.9 times as long as cuBLASLt on every shape here, against 1.02–1.13 times on the Blackwell partition.</p>
      <p>The fusion that matters for FlashNeRD is SwiGLU. The packed projection writes the gate and up halves of the feedforward, 2,048 of its 2,688 columns, and the next kernel reads them back to form silu(gate) · up. A dual GEMM computes both halves in one pass over its input and writes only the product. I derived one in CUTLASS from the same example without changing its main loop: the gate and up weight columns are interleaved in blocks of half the CTA tile's width, so that every tile accumulates gate and up of the same features, and the epilogue writes silu(gate) · up from registers. The cuTile version keeps two accumulators.</p>
    </div>
    {t["SWIGLU"]}
    <div class="col">
      <p class="fignote">silu(Z W<sub>gate</sub>) · (Z W<sub>up</sub>) with K = 512 and 1,024 features. "cuBLASLt + SwiGLU kernel" is one <code>wp.gemm</code> into [gate | up] followed by a vectorized Warp kernel. All outputs agree with PyTorch to BF16 rounding.</p>
      <p>The CUTLASS dual GEMM takes as long as the GEMM alone and removes the SwiGLU pass, 1.25–1.52× faster than the unfused pair. The cuTile version is slower than the unfused pair on this GPU.</p>
      <p>FlashNeRD already folds SwiGLU into its attention kernel, which reads gate and up while it reads queries, keys and values, so the comparison has to include that kernel. The table composes one block of the rolling step from measured kernels: today the packed GEMM and the attention-and-SwiGLU kernel; with the fusion, a GEMM for queries, keys and values only, the CUTLASS SwiGLU GEMM and the same attention kernel without SwiGLU. The projected step subtracts the savings of all four blocks from the measured step.</p>
    </div>
    {t["STEP"]}
    <div class="col">
      <p class="fignote">One block of the rolling step, BF16, the default FlashNeRD; times of the separate kernels from CUDA graph replays. "Step now" is the measured Warp step in the same session; the projection assumes that the kernels keep their isolated times inside the step.</p>
      <p>The rolling step would be 1.08–1.21× faster, most at 16,384 and 65,536 worlds, where gate and up are the largest memory traffic of a block. Training would gain less. The backward pass needs gate and up, so the forward GEMM must still store them, and the fusion moves to the backward pass: a GEMM for the SwiGLU columns of the output projection's input gradient could compute the gradients of gate and up in its epilogue instead of writing those columns. In the Warp training step that part costs {swiglu_now:.2f} ms per block, {tr["dM_full"] - tr["dM_attn"]:.2f} ms in the GEMM and {tr["q_full"] - tr["q_attn"]:.2f} ms in the attention backward kernel. A fused GEMM takes at least the {tr["cublaslt_bwd_gemm"]:.2f} ms of the GEMM itself and must still read gate and up and write both gradients, about 540 MB per block. It can therefore save at most {bound:.1f} ms per block, {100 * 4 * bound / tr["step"]:.0f}% of the {tr["step"]:.1f} ms step, and less if that traffic does not overlap with the GEMM. The cuTile version of this kernel takes {tr["cutile_bwd"]:.2f} ms, more than <code>wp.gemm</code> followed by a Warp kernel ({tr["cublaslt_bwd_unfused"]:.2f} ms); I did not write it in CUTLASS.</p>
      <p>In short, a <code>wp.gemm</code> built on CUTLASS would help FlashNeRD through one fused epilogue, not through faster GEMMs: about 1.1–1.2× in rollouts and at most a few percent in training, provided the weight-gradient GEMMs keep cuBLASLt's split-K. That points to a dual-GEMM SwiGLU option next to cuBLASLt rather than to replacing it. cuTile does not reach cuBLASLt's speed on this GPU.</p>
      <h3>What carries over</h3>"""

s = open(report, encoding="utf-8").read()


def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:100], s.count(a))
    s = s.replace(a, b)


rep("      <h3>What carries over</h3>", block)
rep(
    "        <li>Features tuned on one architecture need a guard on others:",
    "        <li>A GEMM library helps FlashNeRD through fusion, not speed: on this GPU the CUTLASS example ties cuBLASLt (and loses on weight gradients), while a dual GEMM for SwiGLU would make the rolling step 1.08–1.21× faster.</li>\n        <li>Features tuned on one architecture need a guard on others:",
)
rep(
    "A GEMM with a SwiGLU epilogue would save FlashNeRD about 60 MB of memory traffic per block at 16,384 environments.</li>",
    "A GEMM with a SwiGLU epilogue would save FlashNeRD about 60 MB of memory traffic per block at 16,384 environments; on the RTX 4090, a CUTLASS dual GEMM would make the FlashNeRD rolling step 1.08–1.21× faster (<a href=\"#rtx4090\">RTX 4090 section</a>).</li>",
)
rep(
    "not to wrap another library.</p>",
    "not to wrap another library. For FlashNeRD on an RTX 4090, the <a href=\"#rtx4090\">RTX 4090 section</a> measures what CUTLASS and cuTile would change.</p>",
)
open(report, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
