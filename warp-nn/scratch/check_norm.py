import numpy as np, torch, warp as wp, time
wp.config.quiet = True
import warp_nn.nn as nn
rng = np.random.default_rng(0)
def check(name, m, tm, B, F):
    x0 = rng.uniform(-1, 1, (B, F)).astype(np.float32) * 3 + 0.5
    with torch.no_grad():
        for n, p in tm.named_parameters():
            p.copy_(torch.from_numpy(rng.uniform(0.5, 1.5, p.shape).astype(np.float32)))
            getattr(m, n).data.assign(wp.from_torch(p.detach().clone()))
    x = wp.array(x0, device="cuda:0", requires_grad=True)
    tx = torch.tensor(x0, device="cuda", requires_grad=True)
    gy = rng.uniform(-1, 1, (B, F)).astype(np.float32)
    tape = wp.Tape()
    with tape:
        y = m(x)
    tape.backward(grads={y: wp.array(gy, device="cuda:0")})
    ty = tm(tx); ty.backward(torch.tensor(gy, device="cuda"))
    errs = {"y": np.abs(y.numpy() - ty.detach().cpu().numpy()).max(), "dx": np.abs(x.grad.numpy() - tx.grad.cpu().numpy()).max()}
    for n, p in tm.named_parameters():
        errs["d" + n] = np.abs(getattr(m, n).data.grad.numpy().reshape(p.shape) - p.grad.cpu().numpy()).max() / max(1, np.abs(p.grad.cpu().numpy()).max())
    print(f"{name:10s} B={B:5d} F={F:4d} " + " ".join(f"{k}={v:.1e}" for k, v in errs.items()))
for B, F in [(1, 256), (50, 256), (4096, 256), (300, 100), (64, 1000), (8, 7)]:
    check("LayerNorm", nn.LayerNorm(F), torch.nn.LayerNorm(F).cuda(), B, F)
    check("RMSNorm", nn.RMSNorm(F), torch.nn.RMSNorm(F).cuda(), B, F)
check("LN nobias", nn.LayerNorm(64, bias=False), torch.nn.LayerNorm(64, bias=False).cuda(), 100, 64)
check("LN noaff", nn.LayerNorm(64, elementwise_affine=False), torch.nn.LayerNorm(64, elementwise_affine=False).cuda(), 100, 64)
def check3(name, m, tm, shape):
    global rng
    x0 = (rng.uniform(-1, 1, shape) * 3 + 0.5).astype(np.float32)
    with torch.no_grad():
        for n, p in tm.named_parameters():
            p.copy_(torch.from_numpy(rng.uniform(0.5, 1.5, p.shape).astype(np.float32)))
            getattr(m, n).data.assign(wp.from_torch(p.detach().clone().reshape(getattr(m, n).data.shape)))
    x = wp.array(x0, device="cuda:0", requires_grad=True)
    tx = torch.tensor(x0, device="cuda", requires_grad=True)
    gy = rng.uniform(-1, 1, shape).astype(np.float32)
    tape = wp.Tape()
    with tape:
        y = m(x)
    tape.backward(grads={y: wp.array(gy, device="cuda:0")})
    ty = tm(tx); ty.backward(torch.tensor(gy, device="cuda"))
    errs = {"y": np.abs(y.numpy() - ty.detach().cpu().numpy()).max(), "dx": np.abs(x.grad.numpy() - tx.grad.cpu().numpy()).max()}
    for n, p in tm.named_parameters():
        errs["d" + n] = np.abs(getattr(m, n).data.grad.numpy().reshape(p.shape) - p.grad.cpu().numpy()).max() / max(1, np.abs(p.grad.cpu().numpy()).max())
    print(f"{name:12s} {str(shape):16s} " + " ".join(f"{k}={v:.1e}" for k, v in errs.items()))
for shape in [(1, 16, 64), (50, 16, 64), (3000, 16, 64), (7, 16, 5, 3), (9, 16, 100)]:
    check3("GroupNorm", nn.GroupNorm(4, 16), torch.nn.GroupNorm(4, 16).cuda(), shape)
    check3("InstNorm", nn.InstanceNorm(16), torch.nn.InstanceNorm1d(16).cuda() if len(shape) == 3 else torch.nn.InstanceNorm2d(16).cuda(), shape)
    check3("InstNormAff", nn.InstanceNorm(16, affine=True), (torch.nn.InstanceNorm1d if len(shape) == 3 else torch.nn.InstanceNorm2d)(16, affine=True).cuda(), shape)
check3("GroupNorm1", nn.GroupNorm(1, 16), torch.nn.GroupNorm(1, 16).cuda(), (40, 16, 64))
check3("GroupNorm16", nn.GroupNorm(16, 16), torch.nn.GroupNorm(16, 16).cuda(), (40, 16, 64))
