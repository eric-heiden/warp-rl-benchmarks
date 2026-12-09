import numpy as np, torch, warp as wp
wp.config.quiet = True
import warp_nn.nn as nn
from benchmarks.benchmark_newton_networks import ActuatorMLP, torch_mlp
for in_size in (2, 6):
    m = ActuatorMLP(input_size=in_size); t = torch_mlp(in_size).cuda()
    lin = [l for l in m.mlp.modules() if type(l).__name__ == "Linear"]
    tl = [l for l in t if isinstance(l, torch.nn.Linear)]
    with torch.no_grad():
        for a, b in zip(lin, tl):
            b.weight.copy_(wp.to_torch(a.weight.data)); b.bias.copy_(wp.to_torch(a.bias.data).view(-1))
    x = np.random.default_rng(0).uniform(-1, 1, (4096, in_size)).astype(np.float32)
    y = m(wp.array(x, device="cuda:0")).numpy()
    print("fused plan:", type(m.mlp._fused).__name__, "sizes", m.mlp._fused.sizes if m.mlp._fused else None)
    with torch.no_grad(): r = t(torch.tensor(x, device="cuda")).cpu().numpy()
    print(f"input {in_size}: max|warp-torch| = {np.abs(y - r).max():.2e}")
