import time, warp as wp
wp.config.quiet = True
from warp_nn.modules.layers import _conv_backward as cb
for shape in [(16, 3, 3, 3), (32, 16, 1, 3)]:
    ig, wg, CB, RB, R = cb._create_kernels(shape, 1, (1, 1), (1, 1), (1, 1))
    for k in (ig, wg):
        t0 = time.perf_counter(); wp.load_module(k.module, device="cuda:0"); print(shape, k.key, f"CB={CB} RB={RB}", f"{time.perf_counter() - t0:.1f} s", flush=True)
    fk, _ = cb._create_forward_kernel(shape, 1, (1, 1), (1, 1), (1, 1), True)
    t0 = time.perf_counter(); wp.load_module(fk.module, device="cuda:0"); print(shape, "forward", f"{time.perf_counter() - t0:.1f} s", flush=True)
