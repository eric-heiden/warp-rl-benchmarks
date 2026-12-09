"""FlashNeRD's GEMMs with cuBLASLt (warp_nn.linalg.gemm) and with cuTile (autotuned over tile shapes), the fused SwiGLU projection
and the fused SwiGLU backward GEMM in cuTile. BF16 operands, FP32 accumulation. One JSON line per measurement.

    python bench_cutile.py out.jsonl [plain|swiglu|backward]
"""

import json
import sys
import time

import cuda.tile as ct
import torch
import warp as wp
from warp_nn import linalg

wp.config.quiet = True
wp.init()
OUT = sys.argv[1]
TILES = [(128, 128, 32), (128, 256, 32), (256, 128, 32), (128, 128, 64), (64, 128, 64), (128, 64, 64), (64, 64, 64)]
ConstInt = ct.Constant[int]
ConstBool = ct.Constant[bool]


@ct.kernel
def gemm_kernel(a, b, c, tm: ConstInt, tn: ConstInt, tk: ConstInt, a_t: ConstBool, b_t: ConstBool, nk: ConstInt):
    """c = a @ b; a_t: ``a`` is stored transposed ([K, M]); b_t: ``b`` is stored transposed ([N, K])."""
    bm, bn = ct.bid(0), ct.bid(1)
    acc = ct.full((tm, tn), 0, dtype=ct.float32)
    for kk in range(nk):
        if a_t:
            ta = ct.load(a, (bm, kk), shape=(tm, tk), order=(1, 0))
        else:
            ta = ct.load(a, (bm, kk), shape=(tm, tk))
        if b_t:
            tb = ct.load(b, (kk, bn), shape=(tk, tn), order=(1, 0))
        else:
            tb = ct.load(b, (kk, bn), shape=(tk, tn))
        acc = ct.mma(ta, tb, acc)
    ct.store(c, (bm, bn), tile=acc.astype(c.dtype))


@ct.kernel
def swiglu_kernel(z, wg, wu, f, tm: ConstInt, tn: ConstInt, tk: ConstInt, nk: ConstInt):
    """f = silu(z @ wg) * (z @ wu): two accumulators from one pass over z."""
    bm, bn = ct.bid(0), ct.bid(1)
    acc_g = ct.full((tm, tn), 0, dtype=ct.float32)
    acc_u = ct.full((tm, tn), 0, dtype=ct.float32)
    for kk in range(nk):
        tz = ct.load(z, (bm, kk), shape=(tm, tk))
        acc_g = ct.mma(tz, ct.load(wg, (kk, bn), shape=(tk, tn)), acc_g)
        acc_u = ct.mma(tz, ct.load(wu, (kk, bn), shape=(tk, tn)), acc_u)
    out = acc_g / (1.0 + ct.exp(-acc_g)) * acc_u
    ct.store(f, (bm, bn), tile=out.astype(f.dtype))


@ct.kernel
def swiglu_backward_kernel(dh, w, g, u, dg, du, tm: ConstInt, tn: ConstInt, tk: ConstInt, nk: ConstInt):
    """df = dh @ w^T (w: [ffn, width], the SwiGLU rows of the output projection), then in the epilogue
    dg = df * u * silu'(g) and du = df * silu(g), with g and u loaded from the forward pass."""
    bm, bn = ct.bid(0), ct.bid(1)
    acc = ct.full((tm, tn), 0, dtype=ct.float32)
    for kk in range(nk):
        acc = ct.mma(ct.load(dh, (bm, kk), shape=(tm, tk)), ct.load(w, (kk, bn), shape=(tk, tn), order=(1, 0)), acc)
    gt = ct.load(g, (bm, bn), shape=(tm, tn)).astype(ct.float32)
    ut = ct.load(u, (bm, bn), shape=(tm, tn)).astype(ct.float32)
    sg = 1.0 / (1.0 + ct.exp(-gt))
    ct.store(dg, (bm, bn), tile=(acc * ut * sg * (1.0 + gt * (1.0 - sg))).astype(dg.dtype))
    ct.store(du, (bm, bn), tile=(acc * gt * sg).astype(du.dtype))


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
    warm(fn)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(per):
            fn()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        graph.replay()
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


def launcher(kernel, grid, args):
    return lambda: ct.launch(torch.cuda.current_stream(), grid, kernel, args)


def record(**rec):
    print(json.dumps(rec), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


def autotune(name, make, check):
    """Fastest valid tile: ``make(tile)`` returns a launcher or None, ``check()`` the max error after a launch."""
    best = None
    for tile in TILES:
        fn = make(tile)
        if fn is None:
            continue
        try:
            fn()
            torch.cuda.synchronize()
            err = check()
            t = graph_time(fn)
        except Exception as e:  # noqa: BLE001
            print(f"   {name} {tile}: {type(e).__name__}: {str(e)[:150]}", flush=True)
            continue
        if err is None or err > 0.05:
            print(f"   {name} {tile}: wrong result (max relative error {err})", flush=True)
            continue
        if best is None or t < best[0]:
            best = (t, tile, err)
    return best


def plain(name, m, n, k, a_major, b_major, out_dtype=torch.bfloat16):
    a = (torch.randn(m, k, device="cuda") * 0.1).to(torch.bfloat16)
    b = (torch.randn(k, n, device="cuda") * 0.1).to(torch.bfloat16)
    a_st = a if a_major == "k" else a.t().contiguous()  # stored layouts
    b_st = b if b_major == "n" else b.t().contiguous()
    c = torch.zeros(m, n, device="cuda", dtype=out_dtype)
    ref = a.float() @ b.float()
    scale = ref.abs().max().item()
    wc = wp.from_torch(c)
    t_blas = warp_time(
        lambda: linalg.gemm(wp.from_torch(a_st), wp.from_torch(b_st), wc, trans_a=a_major == "m", trans_b=b_major == "k")
    )

    def make(tile):
        tm, tn, tk = tile
        if m % tm or n % tn or k % tk:
            return None
        return launcher(gemm_kernel, (m // tm, n // tn, 1), (a_st, b_st, c, tm, tn, tk, a_major == "m", b_major == "k", k // tk))

    def check():
        return (c.float() - ref).abs().max().item() / scale

    best = autotune(name, make, check)
    flops = 2.0 * m * n * k
    record(
        kind="plain",
        name=name,
        m=m,
        n=n,
        k=k,
        cublaslt_ms=t_blas,
        cutile_ms=best[0] if best else None,
        cutile_tile=best[1] if best else None,
        cublaslt_tflops=flops / t_blas / 1e9,
        cutile_tflops=flops / best[0] / 1e9 if best else None,
    )


def vec8(a):
    V = wp.types.vector(8, a.dtype)
    return wp.array(ptr=a.ptr, shape=(a.shape[0], a.shape[1] // 8), strides=(a.strides[0], 16), dtype=V, device=a.device)


V8 = wp.types.vector(8, wp.bfloat16)


@wp.kernel
def swiglu_fwd(gu: wp.array2d[V8], f: wp.array2d[V8], nf: int):
    i, j = wp.tid()
    g = gu[i, j]
    u = gu[i, nf + j]
    o = V8()
    for e in range(8):
        x = float(g[e])
        o[e] = wp.bfloat16(x / (1.0 + wp.exp(-x)) * float(u[e]))
    f[i, j] = o


@wp.kernel
def swiglu_bwd(df: wp.array2d[V8], gu: wp.array2d[V8], dgu: wp.array2d[V8], nf: int):
    i, j = wp.tid()
    d = df[i, j]
    g = gu[i, j]
    u = gu[i, nf + j]
    og = V8()
    ou = V8()
    for e in range(8):
        x = float(g[e])
        sg = 1.0 / (1.0 + wp.exp(-x))
        og[e] = wp.bfloat16(float(d[e]) * float(u[e]) * sg * (1.0 + x * (1.0 - sg)))
        ou[e] = wp.bfloat16(float(d[e]) * x * sg)
    dgu[i, j] = og
    dgu[i, nf + j] = ou


def swiglu(name, m, ffn, k):
    z = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
    wg = (torch.randn(k, ffn, device="cuda") * 0.05).to(torch.bfloat16)
    wu = (torch.randn(k, ffn, device="cuda") * 0.05).to(torch.bfloat16)
    ref = torch.nn.functional.silu(z.float() @ wg.float()) * (z.float() @ wu.float())
    scale = ref.abs().max().item()
    w_gu = torch.cat((wg, wu), 1).contiguous()
    gu = torch.empty(m, 2 * ffn, device="cuda", dtype=torch.bfloat16)
    f = torch.zeros(m, ffn, device="cuda", dtype=torch.bfloat16)
    wz, wwgu, wgu, wf = wp.from_torch(z), wp.from_torch(w_gu), wp.from_torch(gu), wp.from_torch(f)

    def unfused():
        linalg.gemm(wz, wwgu, wgu)
        wp.launch(swiglu_fwd, dim=(m, ffn // 8), inputs=[vec8(wgu), vec8(wf), ffn // 8])

    t_gemm = warp_time(lambda: linalg.gemm(wz, wwgu, wgu))
    t_unfused = warp_time(unfused)

    def make(tile):
        tm, tn, tk = tile
        if m % tm or ffn % tn or k % tk:
            return None
        return launcher(swiglu_kernel, (m // tm, ffn // tn, 1), (z, wg, wu, f, tm, tn, tk, k // tk))

    def check():
        return (f.float() - ref).abs().max().item() / scale

    best = autotune(name, make, check)
    record(
        kind="swiglu",
        name=name,
        m=m,
        ffn=ffn,
        k=k,
        cublaslt_gemm_ms=t_gemm,
        cublaslt_plus_kernel_ms=t_unfused,
        cutile_fused_ms=best[0] if best else None,
        cutile_tile=best[1] if best else None,
    )


def backward(name, m, ffn, width):
    """The SwiGLU part of the backward pass of a block: df = dH W_f^T, then the gradients of gate and up."""
    dh = (torch.randn(m, width, device="cuda") * 0.1).to(torch.bfloat16)
    w = (torch.randn(ffn, width, device="cuda") * 0.05).to(torch.bfloat16)  # the SwiGLU rows of W_out
    gu = (torch.randn(m, 2 * ffn, device="cuda")).to(torch.bfloat16)
    g, u = gu[:, :ffn], gu[:, ffn:]
    df_ref = dh.float() @ w.float().t()
    sg = torch.sigmoid(g.float())
    dg_ref = df_ref * u.float() * sg * (1.0 + g.float() * (1.0 - sg))
    scale = dg_ref.abs().max().item()
    df = torch.empty(m, ffn, device="cuda", dtype=torch.bfloat16)
    dgu = torch.zeros(m, 2 * ffn, device="cuda", dtype=torch.bfloat16)
    wdh, ww, wdf, wgu, wdgu = (wp.from_torch(x) for x in (dh, w, df, gu, dgu))

    def unfused():
        linalg.gemm(wdh, ww, wdf, trans_b=True)
        wp.launch(swiglu_bwd, dim=(m, ffn // 8), inputs=[vec8(wdf), vec8(wgu), vec8(wdgu), ffn // 8])

    t_gemm = warp_time(lambda: linalg.gemm(wdh, ww, wdf, trans_b=True))
    t_unfused = warp_time(unfused)
    dg, du = dgu[:, :ffn], dgu[:, ffn:]

    def make(tile):
        tm, tn, tk = tile
        if m % tm or ffn % tn or width % tk:
            return None
        return launcher(swiglu_backward_kernel, (m // tm, ffn // tn, 1), (dh, w, g, u, dg, du, tm, tn, tk, width // tk))

    def check():
        return (dg.float() - dg_ref).abs().max().item() / scale

    best = autotune(name, make, check)
    record(
        kind="swiglu_backward",
        name=name,
        m=m,
        ffn=ffn,
        k=width,
        cublaslt_gemm_ms=t_gemm,
        cublaslt_plus_kernel_ms=t_unfused,
        cutile_fused_ms=best[0] if best else None,
        cutile_tile=best[1] if best else None,
    )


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
        plain("weight gradient dW_in = Z^T dP", 512, 2688, N, "m", "n", torch.float32)
        plain("weight gradient dW_out = M^T dH", 1536, 512, N, "m", "n", torch.float32)
    if which in ("all", "swiglu"):
        for rows in (1024, 4096, 16384, N):
            swiglu(f"SwiGLU projection, {rows} rows", rows, 1024, 512)
    if which in ("all", "backward"):
        backward(f"SwiGLU backward, {N} rows", N, 1024, 512)
