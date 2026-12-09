"""FlashNeRD's GEMMs with cuBLASLt (warp_nn.linalg.gemm) and with CUTLASS (CuTe DSL, Ampere tensor-core GEMM, autotuned over CTA
tiles), and the SwiGLU dual GEMM in CUTLASS. BF16 operands, FP32 accumulation. One JSON line per measurement.

    python bench_cutlass.py out.jsonl
"""

import json
import sys
import time

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import warp as wp
from warp_nn import linalg

import fused_gemm as fg

wp.config.quiet = True
wp.init()
OUT = sys.argv[1]
TILES = [  # (bM, bN, bK), atom layout, stages; (256, 128) crashes and bN = 64 computes wrong results in this example
    ((128, 128, 32), (2, 2, 1), 3),
    ((128, 128, 32), (2, 2, 1), 4),
    ((128, 256, 32), (2, 4, 1), 3),
    ((128, 128, 64), (2, 2, 1), 3),
    ((64, 128, 32), (2, 2, 1), 4),
    ((64, 256, 32), (2, 4, 1), 3),
]
TDTYPE = {cutlass.BFloat16: torch.bfloat16, cutlass.Float32: torch.float32}


def warm(fn, seconds=0.3):
    """Run fn for a while, so that the GPU reaches its boost clock before timing."""
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(10):
            fn()
        torch.cuda.synchronize()


def graph_time(fn, per=20, reps=10):
    """Median milliseconds per call over ``reps`` replays of a CUDA graph of ``per`` calls."""
    warm(fn)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(per):
            fn()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / per * 1e3)
    return min(times)  # best of the replays: the desktop GPU is shared with other applications


def warp_time(fn, per=20, reps=10):
    warm(fn)
    with wp.ScopedCapture() as cap:
        for _ in range(per):
            fn()
    times = []
    for _ in range(reps):
        wp.synchronize_device()
        t0 = time.perf_counter()
        wp.capture_launch(cap.graph)
        wp.synchronize_device()
        times.append((time.perf_counter() - t0) / per * 1e3)
    return min(times)  # best of the replays: the desktop GPU is shared with other applications


def operands(m, n, k, a_major, b_major, c_dtype):
    """A (1, m, k), B (1, k, n), C (1, m, n) torch tensors with the requested major modes."""
    a = torch.randn(1, m, k, device="cuda") if a_major == "k" else torch.randn(1, k, m, device="cuda").permute(0, 2, 1)
    b = torch.randn(1, k, n, device="cuda") if b_major == "n" else torch.randn(1, n, k, device="cuda").permute(0, 2, 1)
    a, b = (a * 0.1).to(torch.bfloat16), (b * 0.1).to(torch.bfloat16)
    c = torch.zeros(1, m, n, device="cuda", dtype=TDTYPE[c_dtype])
    return a, b, c


def cute_args(a, b, c, a_major, b_major, c_dtype):
    return fg.mark_dynamic_layout(
        a, b, c, 2 if a_major == "k" else 1, 1 if b_major == "k" else 2, 2, cutlass.BFloat16, c_dtype
    )


def cutlass_call(a, b, c, a_major, b_major, c_dtype, tile, atom, stages, swiglu=False):
    a_, b_, c_ = cute_args(a, b, c, a_major, b_major, c_dtype)
    gemm = fg.TensorOpGemm(cutlass.BFloat16, c_dtype, cutlass.Float32, atom, False, tile, stages, swiglu)
    from cutlass.cute.runtime import make_fake_stream

    fn = cute.compile(fg.bmm, gemm, a_, b_, c_, make_fake_stream())
    return lambda: fn(a_, b_, c_, cuda.CUstream(torch.cuda.current_stream().cuda_stream))


def record(**rec):
    print(json.dumps(rec), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


def plain(name, m, n, k, a_major, b_major, c_dtype=cutlass.BFloat16):
    a, b, c = operands(m, n, k, a_major, b_major, c_dtype)
    ref = (a.float() @ b.float()).to(c.dtype).float()
    # cuBLASLt through warp_nn.linalg.gemm on the same memory
    wa = wp.from_torch(a[0]) if a_major == "k" else wp.from_torch(a[0].transpose(0, 1).contiguous())
    wb = wp.from_torch(b[0]) if b_major == "n" else wp.from_torch(b[0].transpose(0, 1).contiguous())
    wc = wp.from_torch(c[0])
    gk = dict(trans_a=a_major == "m", trans_b=b_major == "k")
    t_blas = warp_time(lambda: linalg.gemm(wa, wb, wc, **gk))
    err_blas = (c[0].float() - ref[0]).abs().max().item()
    best = None
    for tile, atom, stages in TILES:
        try:
            fn = cutlass_call(a, b, c, a_major, b_major, c_dtype, tile, atom, stages)
            c.zero_()
            fn()
            torch.cuda.synchronize()
            err = (c.float() - ref).abs().max().item()
            t = graph_time(fn)
        except Exception as e:  # noqa: BLE001 (a tile that does not fit this shape or the shared memory)
            print(f"   {name} {tile}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        if err > 0.05 * max(ref.abs().max().item(), 1.0):
            print(f"   {name} {tile}: wrong result (max error {err})", flush=True)
            continue
        if best is None or t < best[0]:
            best = (t, tile, stages, err)
    flops = 2.0 * m * n * k
    record(
        kind="plain",
        name=name,
        m=m,
        n=n,
        k=k,
        cublaslt_ms=t_blas,
        cutlass_ms=best[0] if best else None,
        cutlass_tile=best[1] if best else None,
        cutlass_stages=best[2] if best else None,
        cublaslt_tflops=flops / t_blas / 1e9,
        cutlass_tflops=flops / best[0] / 1e9 if best else None,
        err_cublaslt=err_blas,
        err_cutlass=best[3] if best else None,
    )


def swiglu(name, m, ffn, k):
    """silu(Z W_gate) * (Z W_up), [m, ffn]: CUTLASS dual GEMM, against cuBLASLt for both halves (one GEMM of
    2 ffn columns, as FlashNeRD's packed projection) followed by an elementwise SwiGLU kernel."""
    z = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
    wg = (torch.randn(k, ffn, device="cuda") * 0.05).to(torch.bfloat16)
    wu = (torch.randn(k, ffn, device="cuda") * 0.05).to(torch.bfloat16)
    ref = torch.nn.functional.silu((z.float() @ wg.float()).to(torch.bfloat16).float()) * (
        (z.float() @ wu.float()).to(torch.bfloat16).float()
    )
    # unfused: one cuBLASLt GEMM into [gate | up], then silu(gate) * up
    w_gu = torch.cat((wg, wu), 1).contiguous()
    gu = torch.empty(m, 2 * ffn, device="cuda", dtype=torch.bfloat16)
    f = torch.empty(m, ffn, device="cuda", dtype=torch.bfloat16)
    wz, wwgu, wgu, wf = wp.from_torch(z), wp.from_torch(w_gu), wp.from_torch(gu), wp.from_torch(f)
    swiglu_kernel = make_swiglu_kernel(ffn)

    def unfused():
        linalg.gemm(wz, wwgu, wgu)
        wp.launch(swiglu_kernel, dim=(m, ffn // 8), inputs=[vec8(wgu), vec8(wf)])

    t_gemm = warp_time(lambda: linalg.gemm(wz, wwgu, wgu))
    t_unfused = warp_time(unfused)
    unfused()
    wp.synchronize_device()
    err_unfused = (f.float() - ref).abs().max().item()
    best = None
    for tile, atom, stages in TILES:
        half = tile[1] // 2
        if ffn % half:
            continue
        # interleave the gate and up columns in blocks of bN / 2
        blocks = [w[:, j : j + half] for j in range(0, ffn, half) for w in (wg, wu)]
        b = torch.cat(blocks, 1).contiguous().unsqueeze(0)
        c = torch.zeros(1, m, ffn, device="cuda", dtype=torch.bfloat16)
        try:
            fn = cutlass_call(z.unsqueeze(0), b, c, "k", "n", cutlass.BFloat16, tile, atom, stages, swiglu=True)
            fn()
            torch.cuda.synchronize()
            err = (c[0].float() - ref).abs().max().item()
            t = graph_time(fn)
        except Exception as e:  # noqa: BLE001
            print(f"   {name} {tile}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            continue
        if err > 0.05 * max(ref.abs().max().item(), 1.0):
            print(f"   {name} {tile}: wrong result (max error {err})", flush=True)
            continue
        if best is None or t < best[0]:
            best = (t, tile, stages, err)
    record(
        kind="swiglu",
        name=name,
        m=m,
        ffn=ffn,
        k=k,
        cublaslt_gemm_ms=t_gemm,
        cublaslt_plus_kernel_ms=t_unfused,
        cutlass_fused_ms=best[0] if best else None,
        cutlass_tile=best[1] if best else None,
        err_unfused=err_unfused,
        err_fused=best[3] if best else None,
    )


def vec8(a):
    V = wp.types.vector(8, a.dtype)
    return wp.array(ptr=a.ptr, shape=(a.shape[0], a.shape[1] // 8), strides=(a.strides[0], 16), dtype=V, device=a.device)


def make_swiglu_kernel(ffn):
    V = wp.types.vector(8, wp.bfloat16)
    nf = ffn // 8

    @wp.kernel(module="unique")
    def k(gu: wp.array2d[V], f: wp.array2d[V]):
        i, j = wp.tid()
        g = gu[i, j]
        u = gu[i, nf + j]
        o = V()
        for e in range(8):
            x = float(g[e])
            o[e] = wp.bfloat16(x / (1.0 + wp.exp(-x)) * float(u[e]))
        f[i, j] = o

    return k


if __name__ == "__main__":
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    N = 2048 * 32
    if which in ("all", "plain"):
        for rows in (4096, N):
            plain(f"forward packed projection, {rows} rows", rows, 2688, 512, "k", "n")
            plain(f"forward output projection, {rows} rows", rows, 512, 1536, "k", "n")
        plain("forward readout, 65536 rows", N, 256, 600, "k", "n")
        plain("backward dM = dH W_out^T", N, 1536, 512, "k", "k")
        plain("backward dZ = dP W_in^T", N, 512, 2688, "k", "k")
        plain("weight gradient dW_in = Z^T dP", 512, 2688, N, "m", "n", cutlass.Float32)
        plain("weight gradient dW_out = M^T dH", 1536, 512, N, "m", "n", cutlass.Float32)
    if which in ("all", "swiglu"):
        for rows in (1024, 4096, 16384, N):
            swiglu(f"SwiGLU projection, {rows} rows", rows, 1024, 512)
