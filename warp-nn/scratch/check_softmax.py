import numpy as np, torch, warp as wp
wp.config.quiet = True
import warp_nn.nn as nn
rng = np.random.default_rng(0)
for name, m, tf in [("Softmax", nn.Softmax(), lambda t: torch.softmax(t, -1)), ("LogSoftmax", nn.LogSoftmax(), lambda t: torch.log_softmax(t, -1)),
                    ("Softmax d1", nn.Softmax(dim=1), lambda t: torch.softmax(t, 1))]:
    for shape in [(1, 256), (50, 256), (4096, 256), (33, 7), (5, 1000), (6, 3, 40)]:
        x0 = (rng.normal(0, 3, shape)).astype(np.float32)
        x = wp.array(x0, device="cuda:0", requires_grad=True)
        tx = torch.tensor(x0, device="cuda", requires_grad=True)
        gy = rng.uniform(-1, 1, shape).astype(np.float32)
        tape = wp.Tape()
        with tape:
            y = m(x)
        tape.backward(grads={y: wp.array(gy, device="cuda:0")})
        ty = tf(tx); ty.backward(torch.tensor(gy, device="cuda"))
        print(f"{name:10s} {str(shape):12s} y={np.abs(y.numpy() - ty.detach().cpu().numpy()).max():.1e} dx={np.abs(x.grad.numpy() - tx.grad.cpu().numpy()).max():.1e}")
