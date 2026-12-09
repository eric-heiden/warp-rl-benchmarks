import numpy as np, torch, warp as wp
wp.config.quiet = True
import warp_nn.nn as wnn
torch.backends.cudnn.allow_tf32 = False
rng = np.random.default_rng(0)
cases = [
    ("Conv2D 3->16 k3 p1", lambda: wnn.Conv2D(3, 16, 3, padding=1), lambda: torch.nn.Conv2d(3, 16, 3, padding=1), (64, 3, 16, 16)),
    ("Conv2D 16->32 k3 s2 p1", lambda: wnn.Conv2D(16, 32, 3, stride=2, padding=1), lambda: torch.nn.Conv2d(16, 32, 3, stride=2, padding=1), (8, 16, 15, 17)),
    ("Conv2D g2 d2 k(3,2)", lambda: wnn.Conv2D(4, 6, (3, 2), padding=(2, 1), dilation=2, groups=2), lambda: torch.nn.Conv2d(4, 6, (3, 2), padding=(2, 1), dilation=2, groups=2), (5, 4, 9, 8)),
    ("Conv2D nobias", lambda: wnn.Conv2D(3, 5, 5, bias=False), lambda: torch.nn.Conv2d(3, 5, 5, bias=False), (6, 3, 12, 12)),
    ("Conv1D 16->32 k3 p1", lambda: wnn.Conv1D(16, 32, 3, padding=1), lambda: torch.nn.Conv1d(16, 32, 3, padding=1), (64, 16, 64)),
    ("Conv1D s3 d2 g4", lambda: wnn.Conv1D(8, 12, 4, stride=3, dilation=2, padding=3, groups=4), lambda: torch.nn.Conv1d(8, 12, 4, stride=3, dilation=2, padding=3, groups=4), (7, 8, 40)),
]
for name, wf, tf, shape in cases:
    m, tm = wf(), tf().cuda()
    with torch.no_grad():
        for n, p in tm.named_parameters():
            p.copy_(wp.to_torch(getattr(m, n).data).reshape(p.shape))
    x0 = rng.normal(size=shape).astype(np.float32)
    x = wp.array(x0, device="cuda:0", requires_grad=True); tx = torch.tensor(x0, device="cuda", requires_grad=True)
    tape = wp.Tape()
    with tape:
        y = m(x)
    gy = rng.normal(size=y.shape).astype(np.float32)
    tape.backward(grads={y: wp.array(gy, device="cuda:0")})
    ty = tm(tx); ty.backward(torch.tensor(gy, device="cuda"))
    e = {"y": np.abs(y.numpy() - ty.detach().cpu().numpy()).max(), "dx": np.abs(x.grad.numpy() - tx.grad.cpu().numpy()).max()}
    for n, p in tm.named_parameters():
        g = getattr(m, n).data.grad.numpy().reshape(p.shape); tg = p.grad.cpu().numpy()
        e["d" + n + "(rel)"] = np.abs(g - tg).max() / max(1, np.abs(tg).max())
    print(f"{name:24s} " + " ".join(f"{k}={v:.1e}" for k, v in e.items()), flush=True)
