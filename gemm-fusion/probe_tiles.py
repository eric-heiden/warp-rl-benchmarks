"""Check one CUTLASS configuration in a fresh process: python probe_tiles.py <plain|swiglu> bM bN bK aM aN stages"""

import sys

import cutlass
import torch

sys.argv, args = ["x", "/dev/null"], sys.argv[1:]
exec(open("bench_cutlass.py").read().split("if __name__")[0])
kind = args[0]
bM, bN, bK, aM, aN, stages = map(int, args[1:])
tile, atom = (bM, bN, bK), (aM, aN, 1)
if kind == "plain":
    a, b, c = operands(4096, 2688, 512, "k", "n", cutlass.BFloat16)
    fn = cutlass_call(a, b, c, "k", "n", cutlass.BFloat16, tile, atom, stages)
    fn()
    torch.cuda.synchronize()
    print("plain", tile, stages, "max error", (c.float() - (a.float() @ b.float())).abs().max().item(), "ms", graph_time(fn))
else:
    m, ffn, k = 4096, 1024, 512
    z = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
    wg = (torch.randn(k, ffn, device="cuda") * 0.05).to(torch.bfloat16)
    wu = (torch.randn(k, ffn, device="cuda") * 0.05).to(torch.bfloat16)
    half = bN // 2
    b = torch.cat([w[:, j : j + half] for j in range(0, ffn, half) for w in (wg, wu)], 1).contiguous().unsqueeze(0)
    c = torch.zeros(1, m, ffn, device="cuda", dtype=torch.bfloat16)
    fn = cutlass_call(z.unsqueeze(0), b, c, "k", "n", cutlass.BFloat16, tile, atom, stages, swiglu=True)
    fn()
    torch.cuda.synchronize()
    ref = torch.nn.functional.silu(z.float() @ wg.float()) * (z.float() @ wu.float())
    print("swiglu", tile, stages, "max error", (c[0].float() - ref).abs().max().item(), "ms", graph_time(fn))
