import numpy as np, torch, warp as wp
wp.config.quiet = True
import warp_nn.nn as wnn
rng = np.random.default_rng(0)
for B, C, kw in [(4096, 256, {}), (50, 7, {}), (3, 40, {"affine": False}), (1000, 33, {"track_running_stats": False}), (64, 16, {"momentum": 0.3})]:
    m = wnn.BatchNorm(C, **kw); tm = torch.nn.BatchNorm1d(C, **kw).cuda()
    with torch.no_grad():
        for n, p in tm.named_parameters():
            p.copy_(torch.from_numpy(rng.uniform(0.5, 1.5, p.shape).astype(np.float32)))
            getattr(m, n).data.assign(wp.from_torch(p.detach().clone().reshape(getattr(m, n).data.shape)))
    errs = {}
    for it in range(2):
        x0 = (rng.normal(size=(B, C)) * 2 + 3).astype(np.float32)
        x = wp.array(x0, device="cuda:0", requires_grad=True); tx = torch.tensor(x0, device="cuda", requires_grad=True)
        gy = rng.normal(size=(B, C)).astype(np.float32)
        tape = wp.Tape()
        with tape:
            y = m(x)
        tape.backward(grads={y: wp.array(gy, device="cuda:0")})
        ty = tm(tx); ty.backward(torch.tensor(gy, device="cuda"))
        errs[f"y{it}"] = np.abs(y.numpy() - ty.detach().cpu().numpy()).max()
        errs[f"dx{it}"] = np.abs(x.grad.numpy() - tx.grad.cpu().numpy()).max()
    for n, p in tm.named_parameters():
        errs["d" + n] = np.abs(getattr(m, n).data.grad.numpy().reshape(p.shape) - p.grad.cpu().numpy()).max() / max(1, np.abs(p.grad.cpu().numpy()).max())
    if tm.track_running_stats:
        errs["rmean"] = np.abs(m.running_mean.data.numpy() - tm.running_mean.cpu().numpy()).max()
        errs["rvar"] = np.abs(m.running_var.data.numpy() - tm.running_var.cpu().numpy()).max()
    print(f"B={B} C={C} {kw}: " + " ".join(f"{k}={v:.1e}" for k, v in errs.items()), flush=True)
