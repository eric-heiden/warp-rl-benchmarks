import os, sys, numpy as np, torch, warp as wp
wp.config.quiet = True
from warp_nn.optimizers.adam import Adam
rng = np.random.default_rng(0)
shapes = [(512, 48), (512,), (256, 512), (256,), (12, 256), (12,), (3,)]
for max_norm in (None, 1.0):
    init = [rng.normal(size=s).astype(np.float32) for s in shapes]
    grads = [[rng.normal(size=s).astype(np.float32) for s in shapes] for _ in range(5)]
    ps = [wp.array(a, device="cuda:0", requires_grad=True) for a in init]
    opt = Adam(ps, lr=1e-2, max_norm=max_norm)
    tps = [torch.tensor(a, device="cuda", requires_grad=True) for a in init]
    topt = torch.optim.Adam(tps, lr=1e-2, eps=opt._eps, betas=opt._betas)
    for step in range(5):
        for p, g in zip(ps, grads[step]):
            p.grad.assign(g)
        opt.step()
        for p, g in zip(tps, grads[step]):
            p.grad = torch.tensor(g, device="cuda")
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(tps, max_norm)
        topt.step()
    err = max(np.abs(p.numpy() - t.detach().cpu().numpy()).max() for p, t in zip(ps, tps))
    gerr = max(np.abs(p.grad.numpy() - t.grad.cpu().numpy()).max() for p, t in zip(ps, tps))
    print(f"fused={os.environ.get('WARP_NN_FUSED_OPTIMIZER', '1')} max_norm={max_norm}: max |param - torch| = {err:.1e}, |grad - torch| = {gerr:.1e}, fused table: {getattr(opt, '_fused', None) is not None}")
