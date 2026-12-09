import numpy as np, torch, warp as wp
wp.config.quiet = True
import warp_nn.nn as wnn
torch.backends.cudnn.allow_tf32 = False
m, tm = wnn.Conv2D(3, 16, 3, padding=1), torch.nn.Conv2d(3, 16, 3, padding=1).cuda()
x0 = np.random.default_rng(1).normal(size=(4, 3, 16, 16)).astype(np.float32)
y = m(wp.array(x0, device="cuda:0")).numpy()
with torch.no_grad():
    for n, p in tm.named_parameters():
        p.copy_(wp.to_torch(getattr(m, n).data).reshape(p.shape))
    ty = tm(torch.tensor(x0, device="cuda")).cpu().numpy()
print("max|y|", np.abs(y).max(), "max err", np.abs(y - ty).max(), "frac exactly equal", (y == ty).mean())
