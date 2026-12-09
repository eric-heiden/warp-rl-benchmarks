"""Training step of the VAE example (warp-nn modules, graph captured) vs PyTorch (CUDA graph), synthetic MNIST-like data."""
import os, sys, time, numpy as np, torch, warp as wp
wp.config.quiet = True
from warp_nn import nn, optimizers

B = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("VAE_BATCH", "128"))
TF32 = os.environ.get("TF32", "0") == "1"
torch.backends.cuda.matmul.allow_tf32 = TF32
if TF32:
    from warp_nn.utils import set_allow_tf32
    set_allow_tf32(True)


@wp.kernel
def _reparameterize_kernel(mean: wp.array2d(dtype=wp.float32), logvar: wp.array2d(dtype=wp.float32), seed: wp.array(dtype=int), output: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    rng_state = wp.rand_init(seed[0], mean.shape[0] * i + j)
    output[i, j] = wp.randn(rng_state) * wp.exp(0.5 * logvar[i, j]) + mean[i, j]


class Reparameterize(nn.Module):
    def __init__(self):
        super().__init__()
        self.seed = wp.zeros(1, dtype=int)

    def __call__(self, mean, logvar):
        output = self.cache.get((mean.shape, mean.dtype), lambda: wp.empty(mean.shape, dtype=mean.dtype, device=self.device, requires_grad=True))
        wp.launch(_reparameterize_kernel, dim=mean.shape, inputs=[mean, logvar, self.seed, output], device=self.device)
        return output


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 400); self.a1 = nn.ReLU()
        self.fc21 = nn.Linear(400, 20); self.fc22 = nn.Linear(400, 20)
        self.fc3 = nn.Linear(20, 400); self.a3 = nn.ReLU()
        self.fc4 = nn.Linear(400, 784); self.a4 = nn.Sigmoid()
        self.reparameterize = Reparameterize()
        super().__post_init__()

    def __call__(self, x):
        h1 = self.a1(self.fc1(x))
        mu, logvar = self.fc21(h1), self.fc22(h1)
        z = self.reparameterize(mu, logvar)
        return self.a4(self.fc4(self.a3(self.fc3(z)))), mu, logvar


@wp.kernel
def _bce_loss(prediction: wp.array2d(dtype=wp.float32), target: wp.array2d(dtype=wp.float32), loss: wp.array1d(dtype=wp.float32)):
    i, j = wp.tid()
    wp.atomic_add(loss, 0, -(target[i, j] * wp.max(wp.log(prediction[i, j]), -100.0) + (1.0 - target[i, j]) * wp.max(wp.log(1.0 - prediction[i, j]), -100.0)))


@wp.kernel
def _kld_loss(mu: wp.array2d(dtype=wp.float32), logvar: wp.array2d(dtype=wp.float32), loss: wp.array1d(dtype=wp.float32)):
    i, j = wp.tid()
    wp.atomic_add(loss, 0, -0.5 * (1.0 + logvar[i, j] - wp.pow(mu[i, j], 2.0) - wp.exp(logvar[i, j])))


# block-reduced losses: one atomic addition per block (row) instead of per element
@wp.kernel
def _bce_loss_rows(prediction: wp.array2d(dtype=wp.float32), target: wp.array2d(dtype=wp.float32), loss: wp.array1d(dtype=wp.float32)):
    i, lane = wp.tid()
    s = float(0.0)
    for j in range(lane, prediction.shape[1], 256):
        s += -(target[i, j] * wp.max(wp.log(prediction[i, j]), -100.0) + (1.0 - target[i, j]) * wp.max(wp.log(1.0 - prediction[i, j]), -100.0))
    t = wp.tile_sum(wp.tile(s))
    wp.tile_atomic_add(loss, t)


@wp.kernel
def _kld_loss_rows(mu: wp.array2d(dtype=wp.float32), logvar: wp.array2d(dtype=wp.float32), loss: wp.array1d(dtype=wp.float32)):
    i, lane = wp.tid()
    s = float(0.0)
    for j in range(lane, mu.shape[1], 256):
        s += -0.5 * (1.0 + logvar[i, j] - mu[i, j] * mu[i, j] - wp.exp(logvar[i, j]))
    t = wp.tile_sum(wp.tile(s))
    wp.tile_atomic_add(loss, t)


@wp.func
def _bce(p: float, t: float):
    return -(t * wp.max(wp.log(p), -100.0) + (1.0 - t) * wp.max(wp.log(1.0 - p), -100.0))


@wp.func
def _kld(m: float, lv: float):
    return -0.5 * (1.0 + lv - m * m - wp.exp(lv))


@wp.kernel
def _bce_loss_tiles(prediction: wp.array2d(dtype=wp.float32), target: wp.array2d(dtype=wp.float32), loss: wp.array1d(dtype=wp.float32)):
    i, j = wp.tid()
    p = wp.tile_load(prediction, shape=(16, 64), offset=(i * 16, j * 64))
    t = wp.tile_load(target, shape=(16, 64), offset=(i * 16, j * 64))
    wp.tile_atomic_add(loss, wp.tile_sum(wp.tile_map(_bce, p, t)))


@wp.kernel
def _kld_loss_tiles(mu: wp.array2d(dtype=wp.float32), logvar: wp.array2d(dtype=wp.float32), loss: wp.array1d(dtype=wp.float32)):
    i = wp.tid()
    m = wp.tile_load(mu, shape=(16, 32), offset=(i * 16, 0))
    lv = wp.tile_load(logvar, shape=(16, 32), offset=(i * 16, 0))
    wp.tile_atomic_add(loss, wp.tile_sum(wp.tile_map(_kld, m, lv)))


def warp_step_fn(reduced):
    model = VAE()
    opt = optimizers.Adam(model.parameters(), lr=1e-3, disable_graph=True)
    x = wp.array(np.random.rand(B, 784).astype(np.float32), requires_grad=False)  # like the torch version
    loss = wp.zeros(1, dtype=wp.float32, requires_grad=True)

    def step():
        loss.zero_()
        tape = wp.Tape()
        with tape:
            rec, mu, logvar = model(x)
            if reduced == "tiles":
                wp.launch_tiled(_bce_loss_tiles, dim=[(B + 15) // 16, (784 + 63) // 64], inputs=[rec, x], outputs=[loss], block_dim=256)
                wp.launch_tiled(_kld_loss_tiles, dim=[(B + 15) // 16], inputs=[mu, logvar], outputs=[loss], block_dim=256)
            elif reduced:
                wp.launch_tiled(_bce_loss_rows, dim=[B], inputs=[rec, x], outputs=[loss], block_dim=256)
                wp.launch_tiled(_kld_loss_rows, dim=[B], inputs=[mu, logvar], outputs=[loss], block_dim=256)
            else:
                wp.launch(_bce_loss, dim=rec.shape, inputs=[rec, x], outputs=[loss])
                wp.launch(_kld_loss, dim=mu.shape, inputs=[mu, logvar], outputs=[loss])
        tape.backward(loss)
        opt.step()
        tape.zero()

    return step


def time_warp(step, reps=10):
    step(); step(); wp.synchronize()
    with wp.ScopedCapture() as c:
        for _ in range(reps):
            step()
    for _ in range(3): wp.capture_launch(c.graph)
    wp.synchronize(); t0 = time.perf_counter(); n = 30
    for _ in range(n): wp.capture_launch(c.graph)
    wp.synchronize(); return (time.perf_counter() - t0) / n / reps * 1e6


class TVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(784, 400); self.fc21 = torch.nn.Linear(400, 20); self.fc22 = torch.nn.Linear(400, 20)
        self.fc3 = torch.nn.Linear(20, 400); self.fc4 = torch.nn.Linear(400, 784)

    def forward(self, x):
        h1 = torch.relu(self.fc1(x)); mu, logvar = self.fc21(h1), self.fc22(h1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return torch.sigmoid(self.fc4(torch.relu(self.fc3(z)))), mu, logvar


def time_torch(compile_mode=None, reps=10):
    m = TVAE().cuda()
    opt = torch.optim.Adam(m.parameters(), lr=torch.tensor(1e-3, device="cuda"), fused=True, capturable=True)
    x = torch.rand(B, 784, device="cuda")
    fwd = torch.compile(m, mode=compile_mode) if compile_mode else m

    def step():
        rec, mu, logvar = fwd(x)
        loss = torch.nn.functional.binary_cross_entropy(rec, x, reduction="sum") - 0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=False)

    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5): step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps): step()
    for _ in range(3): g.replay()
    torch.cuda.synchronize(); t0 = time.perf_counter(); n = 30
    for _ in range(n): g.replay()
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / n / reps * 1e6


if __name__ == "__main__":
    res = {"warp-nn (example losses)": time_warp(warp_step_fn(False)), "warp-nn (block-reduced losses)": time_warp(warp_step_fn(True)), "warp-nn (tile losses)": time_warp(warp_step_fn("tiles")), "torch eager ops, CUDA graph": time_torch()}
    try:
        res["torch.compile, CUDA graph"] = time_torch("max-autotune-no-cudagraphs")
    except Exception as e:
        res["torch.compile, CUDA graph"] = float("nan"); print("compile failed:", repr(e)[:200])
    print(f"VAE training step, batch {B}, tf32={TF32}: " + ", ".join(f"{k} {v:.1f} us" for k, v in res.items()))
