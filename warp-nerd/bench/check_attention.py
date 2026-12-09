"""Fused attention vs torch SDPA: errors, and kernel times at NeRD training size."""
import sys

import numpy as np
import torch
import warp as wp

sys.path.insert(0, ".")
wp.config.quiet = True
wp.init()
from wnerd.attention import attention_backward, attention_forward, attention_forward_last  # noqa: E402
from wnerd.common import timed  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
rng = np.random.default_rng(0)
for B, T, H, D, causal in [(64, 10, 4, 32, True), (17, 16, 2, 64, True), (8, 7, 8, 16, False), (9, 10, 12, 16, True)]:
    C = H * D
    qkv0 = rng.standard_normal((B * T, 3 * C)).astype(np.float32)
    do0 = rng.standard_normal((B * T, C)).astype(np.float32)
    qkv = wp.array(qkv0)
    o = wp.zeros((B * T, C))
    P = wp.zeros(B * H * T * T)
    dqkv = wp.zeros((B * T, 3 * C))
    attention_forward(qkv, o, P, B, T, H, D, causal)
    attention_backward(qkv, o, wp.array(do0), P, dqkv, B, T, H, D, causal)
    t = torch.tensor(qkv0, device="cuda", requires_grad=True)
    q, k, v = t.view(B, T, 3, H, D).permute(2, 0, 3, 1, 4)
    y = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)  # (B, H, T, D)
    yl = y[:, :, -1].reshape(B, C).detach().cpu().numpy()
    y = y.transpose(1, 2).reshape(B * T, C)
    y.backward(torch.tensor(do0, device="cuda"))
    msg = ""
    if causal:
        ol = wp.zeros((B, C))
        attention_forward_last(qkv, ol, B, T, H, D)
        msg = f", last-query err {np.abs(ol.numpy() - yl).max():.1e}"
    print(
        f"B={B} T={T} H={H} D={D} causal={causal}: out err {np.abs(o.numpy() - y.detach().cpu().numpy()).max():.1e}, "
        f"dqkv err {np.abs(dqkv.numpy() - t.grad.cpu().numpy()).max():.1e}{msg}"
    )

# timing at the NeRD-Ant training size
for dt, tdt in ((wp.float32, torch.float32), (wp.bfloat16, torch.bfloat16)):
    B, T, H, D = 512, 10, 12, 32
    C = H * D
    qkv = wp.array(rng.standard_normal((B * T, 3 * C)).astype(np.float32)).view(float)
    qkv = wp.from_torch(wp.to_torch(qkv).to(tdt))
    o = wp.zeros((B * T, C), dtype=dt)
    do = wp.from_torch(torch.randn(B * T, C, device="cuda", dtype=tdt))
    P = wp.zeros(B * H * T * T)
    dqkv = wp.zeros((B * T, 3 * C), dtype=dt)
    f = lambda: attention_forward(qkv, o, P, B, T, H, D)  # noqa: E731
    bw = lambda: attention_backward(qkv, o, do, P, dqkv, B, T, H, D)  # noqa: E731
    f(), bw()
    tf, _ = timed(f, 20)
    tb, _ = timed(bw, 20)
    tq = wp.to_torch(qkv).clone().requires_grad_(True)
    tdo = wp.to_torch(do)

    def sdpa():
        q, k, v = tq.view(B, T, 3, H, D).permute(2, 0, 3, 1, 4)
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    def sdpa_fb():
        y = sdpa().transpose(1, 2).reshape(B * T, C)
        y.backward(tdo)

    for _ in range(3):
        sdpa_fb()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(20):
        sdpa()
    e1.record()
    e1.synchronize()
    sf = e0.elapsed_time(e1) / 20
    e0.record()
    for _ in range(20):
        sdpa_fb()
    e1.record()
    e1.synchronize()
    sfb = e0.elapsed_time(e1) / 20
    print(f"{dt.__name__}: warp fwd {tf * 1e3:.0f} us, bwd {tb * 1e3:.0f} us | torch SDPA fwd {sf * 1e3:.0f} us, fwd+bwd {sfb * 1e3:.0f} us (incl. layout copies)")
