import numpy as np, torch, warp as wp
wp.config.quiet = True
import warp_nn.nn as wnn
rng = np.random.default_rng(0)
cases = [("MaxPool2D(2)", lambda: wnn.MaxPool2D(2), lambda: torch.nn.MaxPool2d(2), (64, 16, 16, 16)),
         ("MaxPool2D(3,s2,p1)", lambda: wnn.MaxPool2D(3, stride=2, padding=1), lambda: torch.nn.MaxPool2d(3, stride=2, padding=1), (5, 3, 11, 9)),
         ("MaxPool1D(2)", lambda: wnn.MaxPool1D(2), lambda: torch.nn.MaxPool1d(2), (64, 16, 64)),
         ("MaxPool1D(3,s1,d2,ceil)", lambda: wnn.MaxPool1D(3, stride=1, dilation=2, ceil_mode=True), lambda: torch.nn.MaxPool1d(3, stride=1, dilation=2, ceil_mode=True), (4, 2, 17))]
for name, wf, tf, shape in cases:
    x0 = rng.permutation(np.prod(shape)).reshape(shape).astype(np.float32)  # distinct values (no ties)
    x = wp.array(x0, device="cuda:0", requires_grad=True); tx = torch.tensor(x0, device="cuda", requires_grad=True)
    m = wf()
    y_inf = m(x).numpy().copy()
    tape = wp.Tape()
    with tape:
        y = m(x)
    gy = rng.normal(size=y.shape).astype(np.float32)
    tape.backward(grads={y: wp.array(gy, device="cuda:0")})
    ty = tf()(tx); ty.backward(torch.tensor(gy, device="cuda"))
    print(f"{name:24s} infer err {np.abs(y_inf - ty.detach().cpu().numpy()).max():.1e} y err {np.abs(y.numpy() - ty.detach().cpu().numpy()).max():.1e} dx err {np.abs(x.grad.numpy() - tx.grad.cpu().numpy()).max():.1e}")
