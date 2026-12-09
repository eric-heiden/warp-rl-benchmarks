import numpy as np, torch, warp as wp
wp.config.quiet = True
import warp_nn.nn as wnn
rng = np.random.default_rng(0)
for shape in [(1, 16, 16, 16), (300, 16, 16, 16), (7, 5, 3), (4, 3, 2, 2, 5), (5, 2, 33, 31)]:
    x0 = rng.normal(size=shape).astype(np.float32)
    x = wp.array(x0, device="cuda:0", requires_grad=True); tx = torch.tensor(x0, device="cuda", requires_grad=True)
    m = wnn.GlobalAvgPool()
    tape = wp.Tape()
    with tape:
        y = m(x)
    gy = rng.normal(size=y.shape).astype(np.float32)
    tape.backward(grads={y: wp.array(gy, device="cuda:0")})
    ty = tx.mean(dim=tuple(range(2, len(shape))), keepdim=True); ty.backward(torch.tensor(gy, device="cuda"))
    print(shape, tuple(y.shape), "y err", np.abs(y.numpy() - ty.detach().cpu().numpy()).max(), "dx err", np.abs(x.grad.numpy() - tx.grad.cpu().numpy()).max())
