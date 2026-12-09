"""Drive the Warp PickCube env into grasping states with the torch-trained policy, then time env.step under
different MuJoCo Warp launch settings (physics unchanged)."""
import sys, time, numpy as np, torch, warp as wp
from wpg import compat
import warp._src.context as wctx
wp.config.quiet = True
compat.set_pdl(True)
from wpg.envs.pick_cube import PickCubeEnv
ck = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
sd = ck["actor_state_dict"]
N = 8192
env = PickCubeEnv(N)
mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
Ws = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]
def policy(obs):
    x = (obs - mean) / (std + 1e-2)
    for k, (w, b) in enumerate(Ws):
        x = x @ w.T + b
        if k < 3: x = torch.nn.functional.elu(x)
    return x
act = wp.zeros((N, 6), dtype=float)
for t in range(150):
    o = wp.to_torch(env.obs)
    with torch.no_grad(): a = policy(o)
    wp.copy(act, wp.from_torch(a.contiguous()))
    env.step(act)
wp.synchronize()
print("nacon after policy rollout:", int(env.d.nacon.numpy()[0]), "mean nefc", float(env.d.nefc.numpy().mean()))
state = {f: wp.clone(getattr(env.d, f)) for f in ("qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat", "time", "qacc_warmstart")}
def restore():
    for f, v in state.items(): wp.copy(getattr(env.d, f), v)
def bench(label):
    restore(); env.step(act); wp.synchronize()
    with compat.scoped_capture() as c:
        env.step(act)
    best = 1e9
    for _ in range(3):
        restore(); wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(5): wp.capture_launch(c.graph)
        wp.synchronize(); best = min(best, (time.perf_counter() - t0) / 5)
    print(f"{label:40s} {best*1e3:8.2f} ms/control step", flush=True)
bench("default")
dev = wp.get_device("cuda:0")
orig = dev.sm_count
for f in (2, 4, 12, 24):
    dev.sm_count = orig * f // 6
    bench(f"JTCJ occupancy factor {f} (default 6)")
dev.sm_count = orig
bd = env.m.block_dim
for name in ("linesearch_iterative", "update_gradient_JTDAJ_dense", "update_gradient_cholesky"):
    base = getattr(bd, name)
    for v in (32, 64, 128, 256):
        if v == base: continue
        setattr(bd, name, v)
        try: bench(f"{name}={v} (default {base})")
        except Exception as e: print(name, v, "failed", str(e)[:100])
    setattr(bd, name, base)
