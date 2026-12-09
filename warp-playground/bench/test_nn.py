import numpy as np, torch, warp as wp
from wpg.nn import ParamSet, MLP
wp.config.quiet = True
d = "cuda:0"; rng = np.random.default_rng(0)
ps = ParamSet(d); mlp = MLP(ps, [5, 128, 128, 128, 3], rng); ps.finalize()
B = 512
x = rng.standard_normal((B, 5)).astype(np.float32); dout = rng.standard_normal((B, 3)).astype(np.float32)
buf = mlp.buffers(B, d)
wx = wp.array(x, device=d); wd = wp.array(dout, device=d)
out = mlp.forward(wx, buf).numpy()
ps.g.zero_(); mlp.backward(wx, buf, wd)
tp = [torch.tensor(ps.p_views[i].numpy(), device="cuda", requires_grad=True) for i in range(len(ps.specs))]
h = torch.tensor(x, device="cuda")
for l in range(mlp.L):
    h = h @ tp[2 * l] + tp[2 * l + 1]
    if l < mlp.L - 1: h = torch.nn.functional.elu(h)
print("fwd err", np.abs(h.detach().cpu().numpy() - out).max())
(h * torch.tensor(dout, device="cuda")).sum().backward()
for i, t in enumerate(tp):
    print(i, ps.specs[i][0], "grad err", float(np.abs(ps.g_views[i].numpy() - t.grad.cpu().numpy()).max()), "ref max", float(t.grad.abs().max()))
