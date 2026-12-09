"""Time the pieces of the Warp FlashNeRD (``../warp-flashnerd``) that a GEMM library with fused epilogues would
replace, per block, BF16, on newton-neural's default FlashNeRD (the model of ``../warp-flashnerd/benchmarks``):

* rolling step: packed projection (q, k, v, gate, up) + attention and SwiGLU kernels, against the q/k/v projection +
  the attention kernel alone (the dual SwiGLU GEMM is timed by bench_cutlass.py / bench_cutile.py);
* training backward: the dM GEMM (attention and SwiGLU columns) + the query kernel with the SwiGLU backward, against
  the dM GEMM of the attention columns + the query kernel without it (the fused SwiGLU backward GEMM is timed by
  bench_cutile.py).

    PYTHONPATH=../warp-flashnerd:../warp-flashnerd/benchmarks python flash_parts.py out.jsonl
"""

import json
import sys
import time

import warp as wp
from bench import build  # ../warp-flashnerd/benchmarks

from warp_flashnerd import WarpFlashNeRD
from warp_flashnerd import _fast as F

wp.config.quiet = True
wp.init()
OUT = sys.argv[1]


def warm(fn, seconds=0.3):
    fn()
    wp.synchronize_device()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(10):
            fn()
        wp.synchronize_device()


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
    return min(times)


def replay_time(fn, per=20, reps=10):
    """For functions that replay their own CUDA graph."""
    warm(fn)
    times = []
    for _ in range(reps):
        wp.synchronize_device()
        t0 = time.perf_counter()
        for _ in range(per):
            fn()
        wp.synchronize_device()
        times.append((time.perf_counter() - t0) / per * 1e3)
    return min(times)


def record(**rec):
    print(json.dumps(rec), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


model = WarpFlashNeRD(build().eval(), dtype="bf16")
cfg = model.cfg
sh = cfg.shapes[0]
n = F.width(model.AT)
C, QKV = sh.C, sh.C + 2 * sh.D

for worlds in (1024, 4096, 16384, 65536):
    st = model.stepper(worlds)
    st.step()
    wp.synchronize_device()
    P, M = st.P[0], st.M[0]
    w_in = model.P16["W_in0"]
    # the stepper's kernels: attention with one warp per world and head, then SwiGLU (``WarpFlashNeRD.mix_step``)
    attn = F.attention_step_heads(sh, model.AT)
    swiglu = F.swiglu_forward_bf16(sh)
    attn_args = [F.view(P, 2), model.P["bias0"], F.view(st.rings[0], 2), st.steps, F.view(M, 2)]

    def mix_attention(worlds=worlds, attn_args=attn_args):
        model._rows(attn, worlds * sh.H, attn_args)

    def mix_full(worlds=worlds, P=P, M=M, mix_attention=mix_attention):
        mix_attention()
        wp.launch(swiglu, dim=(worlds, sh.F // 8), inputs=[P, M])
    record(
        kind="step",
        worlds=worlds,
        packed_gemm_ms=warp_time(lambda: model._gemm(st.zb, w_in, P)),
        qkv_gemm_ms=warp_time(lambda: model._gemm(st.zb, w_in[:, :QKV], P[:, :QKV])),
        mix_full_ms=warp_time(mix_full),
        mix_attention_ms=warp_time(mix_attention),
        step_ms=replay_time(st.step),
    )

tr = model.trainer(2048, 32)
tr.step()
wp.synchronize_device()
N, T = tr.rows, tr.frames
P, dM, dP, ds = tr.P[0], tr.dM[:, : sh.merged], tr.dP[:, : sh.packed], tr.ds[:, : sh.H * sh.S]
w_out = model.P16["W_out0"]
q_args = [F.view(P, 2), F.view(P, n), F.view(dM, 2), F.view(dM, n), tr.prob[0], F.view(dP, 2), F.view(dP, n), ds]
q_full = F.attention_backward_query(sh, T, model.AT, swiglu=True)
q_attn = F.attention_backward_query(sh, T, model.AT, swiglu=False)
f_full = F.attention_forward(sh, T, model.AT, swiglu=True)
f_attn = F.attention_forward(sh, T, model.AT, swiglu=False)
f_args = [F.view(P, 2), F.view(P, n), model.P["bias0"], F.view(tr.M[0], 2), F.view(tr.M[0], n), tr.prob[0]]
record(
    kind="train",
    rows=N,
    dM_full_gemm_ms=warp_time(lambda: model._gemm(tr.dH16, w_out, dM, trans_b=True)),
    dM_attention_gemm_ms=warp_time(lambda: model._gemm(tr.dH16, w_out[:C], dM[:, :C], trans_b=True)),
    backward_query_full_ms=warp_time(lambda: model._rows(q_full, N, q_args)),
    backward_query_attention_ms=warp_time(lambda: model._rows(q_attn, N, q_args)),
    forward_mix_full_ms=warp_time(lambda: model._rows(f_full, N, f_args)),
    forward_mix_attention_ms=warp_time(lambda: model._rows(f_attn, N, f_args)),
    packed_gemm_ms=warp_time(lambda: model._gemm(tr.Z[0], model.P16["W_in0"], P)),
    step_ms=replay_time(tr.step, per=5, reps=5),
)
