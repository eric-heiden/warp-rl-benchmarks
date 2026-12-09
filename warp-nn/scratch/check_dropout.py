import numpy as np, warp as wp
wp.config.quiet = True
import warp_nn.nn as wnn
rng = np.random.default_rng(0)
for p in (0.5, 0.1, 1.0):
    m = wnn.Dropout(p)
    x0 = rng.uniform(1, 2, (300, 256)).astype(np.float32)
    x = wp.array(x0, device="cuda:0", requires_grad=True)
    ys = []
    for it in range(2):
        tape = wp.Tape()
        with tape:
            y = m(x)
        gy = rng.normal(size=y.shape).astype(np.float32)
        x.grad.zero_()
        tape.backward(grads={y: wp.array(gy, device="cuda:0")})
        yn = y.numpy(); kept = yn != 0
        scale = 0 if p == 1 else 1 / (1 - p)
        ok_y = np.allclose(yn[kept], x0[kept] * scale)
        ok_g = np.allclose(x.grad.numpy(), np.where(kept, gy * scale, 0))
        ys.append(kept)
        print(f"p={p} it={it}: kept fraction {kept.mean():.3f} (expect {1 - p:.3f}), y ok {ok_y}, grad ok {ok_g}")
    print("  masks differ between passes:", (ys[0] != ys[1]).any() if p not in (0.0, 1.0) else "n/a")
