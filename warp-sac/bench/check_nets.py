import numpy as np, torch, warp as wp
wp.config.quiet = True
import sys; sys.path.insert(0, ".")
from warpsac.nets import ParamSet, EnsembleMLP
torch.backends.cuda.matmul.allow_tf32 = False
rng = np.random.default_rng(0)
for E, sizes, B in [(2, [7, 32, 24, 3], 64), (1, [5, 300, 130, 4], 96)]:
    ps = ParamSet("cuda:0")
    net = EnsembleMLP(ps, E, sizes, rng, tf32=False)
    ps.finalize()
    for l in range(net.L):  # non-trivial LayerNorm parameters
        if l < net.L - 1:
            net.p(net.gamma[l]).assign(rng.uniform(0.5, 1.5, (E, sizes[l + 1])).astype(np.float32))
            net.p(net.beta[l]).assign(rng.uniform(-0.5, 0.5, (E, sizes[l + 1])).astype(np.float32))
    X = rng.standard_normal((E, B, sizes[0])).astype(np.float32)
    D = rng.standard_normal((E, B, sizes[-1])).astype(np.float32)
    buf = net.buffers(B)
    wX = wp.array(X)
    out = net.forward(wX, buf).numpy() + net.out_bias().numpy()[:, None, :]
    ps.g.zero_()
    net.backward(wX, buf, wp.array(D), param_grads=True, input_grad=True)
    # torch reference
    tW = [torch.tensor(net.p(net.W[l]).numpy(), requires_grad=True) for l in range(net.L)]
    tb = [torch.tensor(net.p(net.b[l]).numpy(), requires_grad=True) for l in range(net.L)]
    tg = [torch.tensor(net.p(i).numpy(), requires_grad=True) for i in net.gamma]
    tbe = [torch.tensor(net.p(i).numpy(), requires_grad=True) for i in net.beta]
    tX = torch.tensor(X, requires_grad=True)
    h = tX
    for l in range(net.L):
        z = torch.bmm(h, tW[l]) + tb[l][:, None, :]
        if l < net.L - 1:
            mu = z.mean(-1, keepdim=True); var = z.var(-1, unbiased=False, keepdim=True)
            u = (z - mu) / torch.sqrt(var + 1e-5) * tg[l][:, None, :] + tbe[l][:, None, :]
            h = torch.nn.functional.silu(u)
        else:
            h = z
    (h * torch.tensor(D)).sum().backward()
    rel = lambda a, b: np.abs(a - b).max() / max(1e-6, np.abs(b).max())
    errs = {"out": rel(out, h.detach().numpy()), "dX": rel(buf["dX"].numpy(), tX.grad.numpy())}
    for l in range(net.L):
        errs[f"dW{l}"] = rel(net.g(net.W[l]).numpy(), tW[l].grad.numpy())
        errs[f"db{l}"] = rel(net.g(net.b[l]).numpy(), tb[l].grad.numpy())
    for l in range(net.L - 1):
        errs[f"dg{l}"] = rel(net.g(net.gamma[l]).numpy(), tg[l].grad.numpy())
        errs[f"dbeta{l}"] = rel(net.g(net.beta[l]).numpy(), tbe[l].grad.numpy())
    print(f"E={E} sizes={sizes}: max rel err {max(errs.values()):.1e}  ({', '.join(f'{k} {v:.0e}' for k, v in errs.items())})")
