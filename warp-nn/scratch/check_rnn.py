import os, numpy as np, warp as wp
wp.config.quiet = True
from benchmarks.benchmark_newton_networks import ActuatorLSTM, ActuatorGRU, _call_lstm, _call_gru
rng = np.random.default_rng(0)
def run(m, call, inputs):
    out = call(m, *inputs)
    first = out[0] if isinstance(out, tuple) else out
    return first.numpy().copy()
B = 1000
for name, mk, call, ins in [
    ("LSTM", lambda: ActuatorLSTM(), _call_lstm, [(B, 1, 2), (B, 8), (B, 8)]),
    ("GRU", lambda: ActuatorGRU(), _call_gru, [(B, 4), (B, 1, 4)]),
    ("GRU stacked tanh", lambda: ActuatorGRU(num_layers=2, apply_tanh=True), _call_gru, [(B, 4), (B, 2, 4)]),
]:
    m = mk()
    inputs = [wp.array(rng.uniform(-1, 1, s).astype(np.float32), device="cuda:0") for s in ins]
    os.environ["WARP_NN_SMALL_RNN"] = "1"; a = run(m, call, inputs)
    os.environ["WARP_NN_SMALL_RNN"] = "0"; b = run(m, call, inputs)
    print(f"{name}: max|small - tiled| = {np.abs(a - b).max():.2e}  (|out| max {np.abs(b).max():.2f})")
# final states vs tiled path, multi-step sequences and bidirectional/stacked modules vs torch
import torch, warp_nn.nn as wnn
torch.manual_seed(0)
for kind in ("LSTM", "GRU"):
    for layers, bidir, T in [(1, False, 1), (2, False, 5), (2, True, 4)]:
        I, H = 3, 4
        m = getattr(wnn, kind)(I, H, num_layers=layers, bidirectional=bidir)
        tm = getattr(torch.nn, kind)(I, H, num_layers=layers, bidirectional=bidir, batch_first=True).cuda()
        with torch.no_grad():
            for name, p in tm.named_parameters():
                p.copy_(wp.to_torch(getattr(m, name).data).reshape(p.shape))
        D = 2 if bidir else 1
        x = torch.randn(300, T, I, device="cuda")
        h0 = torch.randn(D * layers, 300, H, device="cuda")
        c0 = torch.randn(D * layers, 300, H, device="cuda")
        if kind == "LSTM":
            out, (h, c) = m(wp.from_torch(x), (wp.from_torch(h0), wp.from_torch(c0)))
            tout, (th, tc) = tm(x, (h0, c0))
            errs = [np.abs(a.numpy() - b.detach().cpu().numpy()).max() for a, b in ((out, tout), (h, th), (c, tc))]
        else:
            out, h = m(wp.from_torch(x), wp.from_torch(h0))
            tout, th = tm(x, h0)
            errs = [np.abs(a.numpy() - b.detach().cpu().numpy()).max() for a, b in ((out, tout), (h, th))]
        print(kind, layers, "bidir" if bidir else "", "T", T, "max err vs torch", ["%.1e" % e for e in errs])
