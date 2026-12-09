import numpy as np, torch, warp as wp
wp.config.quiet = True
import warp_nn.nn as nn
rng = np.random.default_rng(0)
for B, I, O in [(1, 256, 256), (4096, 256, 256), (50, 48, 512)]:
    lin = nn.Linear(I, O)
    x = wp.array(rng.uniform(-1, 1, (B, I)).astype(np.float32), device="cuda:0", requires_grad=True)
    g = rng.uniform(-1, 1, (B, O)).astype(np.float32)
    tape = wp.Tape()
    with tape:
        y = lin(x)
    tape.backward(grads={y: wp.array(g, device="cuda:0")})
    W = wp.to_torch(lin.weight.data).detach().clone().requires_grad_(); b = wp.to_torch(lin.bias.data).detach().view(-1).clone().requires_grad_()
    xt = torch.tensor(x.numpy(), device="cuda", requires_grad=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    yt = xt @ W.T + b; yt.backward(torch.tensor(g, device="cuda"))
    e = lambda a, r: float(np.abs(a - r.detach().cpu().numpy()).max() / (np.abs(r.detach().cpu().numpy()).max() + 1e-9))
    print(B, I, O, "y", e(y.numpy(), yt), "dx", e(x.grad.numpy(), xt.grad), "dW", e(lin.weight.data.grad.numpy(), W.grad), "db", e(lin.bias.data.grad.numpy().ravel(), b.grad))
