import sys, numpy as np, torch, warp as wp
wp.config.quiet = True
import warp_nn.nn as nn
B = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
m = nn.Sequential(nn.Linear(48, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 12))
x = wp.array(np.random.rand(B, 48).astype(np.float32), device="cuda:0", requires_grad=True)
g = wp.array(np.random.rand(B, 12).astype(np.float32), device="cuda:0")
def step():
    tape = wp.Tape()
    with tape:
        y = m(x)
    tape.backward(grads={y: g})
    tape.zero()
step(); wp.synchronize()
with wp.ScopedCapture() as c:
    step()
for _ in range(20): wp.capture_launch(c.graph)
wp.synchronize()
tm = torch.nn.Sequential(torch.nn.Linear(48, 512), torch.nn.ELU(), torch.nn.Linear(512, 256), torch.nn.ELU(), torch.nn.Linear(256, 128), torch.nn.ELU(), torch.nn.Linear(128, 12)).cuda()
tx = torch.rand(B, 48, device="cuda", requires_grad=True); tg = torch.rand(B, 12, device="cuda")
def tstep():
    y = tm(tx); y.backward(tg)
for _ in range(3): tstep()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3): tstep()
torch.cuda.current_stream().wait_stream(s)
gr = torch.cuda.CUDAGraph()
with torch.cuda.graph(gr):
    tstep()
for _ in range(20): gr.replay()
torch.cuda.synchronize()
