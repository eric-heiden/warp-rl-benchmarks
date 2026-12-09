"""Does cuTile compile and run a tile matmul on this GPU?"""

import cuda.tile as ct
import torch

print("device", torch.cuda.get_device_name(), torch.cuda.get_device_capability())
TM, TN, TK = 64, 64, 32


@ct.kernel
def matmul(a, b, c, tk: ct.Constant[int]):
    bm, bn = ct.bid(0), ct.bid(1)
    acc = ct.full((TM, TN), 0, dtype=ct.float32)
    for k in range(ct.num_tiles(a, axis=1, shape=(TM, TK))):
        ta = ct.load(a, index=(bm, k), shape=(TM, TK))
        tb = ct.load(b, index=(k, bn), shape=(TK, TN))
        acc = ct.mma(ta, tb, acc)
    ct.store(c, index=(bm, bn), tile=acc.astype(c.dtype))


a = torch.randn(256, 128, device="cuda", dtype=torch.float16)
b = torch.randn(128, 256, device="cuda", dtype=torch.float16)
c = torch.empty(256, 256, device="cuda", dtype=torch.float16)
ct.launch(torch.cuda.current_stream(), (256 // TM, 256 // TN, 1), matmul, (a, b, c, TK))
torch.cuda.synchronize()
print("max err", (c.float() - a.float() @ b.float()).abs().max().item())
