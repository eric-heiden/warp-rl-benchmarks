import sys, time, numpy as np, torch, warp as wp
from wpg.nn import ParamSet
from wpg.fused import FusedMLP
wp.config.quiet = True
d = "cuda:0"; rng = np.random.default_rng(0)
tf32 = sys.argv[1] == "1" if len(sys.argv) > 1 else False
sizes = [5, 128, 128, 128, 1]
ps = ParamSet(d); mlp = FusedMLP(ps, sizes, rng, tf32=tf32); ps.finalize()
B = 512
x = rng.standard_normal((B, sizes[0])).astype(np.float32); dout = rng.standard_normal((B, sizes[-1])).astype(np.float32)
buf = mlp.buffers(B, d)
wx = wp.array(x, device=d); wd = wp.array(dout, device=d)
t0 = time.time(); out = mlp.forward(wx, buf).numpy(); print("fwd compile+run s", round(time.time() - t0, 1))
ps.g.zero_()
t0 = time.time(); mlp.backward(wx, buf, wd); wp.synchronize(); print("bwd compile+run s", round(time.time() - t0, 1))
torch.backends.cuda.matmul.allow_tf32 = False
tp = [torch.tensor(ps.p_views[i].numpy(), device="cuda", requires_grad=True) for i in range(len(ps.specs))]
h = torch.tensor(x, device="cuda")
for l in range(mlp.L):
    h = h @ tp[2 * l] + tp[2 * l + 1]
    if l < mlp.L - 1: h = torch.nn.functional.elu(h)
print("fwd err", np.abs(h.detach().cpu().numpy() - out).max())
(h * torch.tensor(dout, device="cuda")).sum().backward()
for i, t in enumerate(tp):
    g = ps.g_views[i].numpy(); r = t.grad.cpu().numpy()
    print(i, ps.specs[i][0], "rel grad err", float(np.abs(g - r).max() / (np.abs(r).max() + 1e-12)))
