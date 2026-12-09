"""Time a captured G1 control step under different MuJoCo Warp block-dim settings (physics unchanged)."""
import time, numpy as np, warp as wp
from wpg import compat
import os
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
wp.config.quiet = True
compat.set_pdl(True)
from wpg.envs.g1_tracking import G1TrackingEnv
N = 4096
env = G1TrackingEnv(N, os.environ.get("G1_TRAJECTORY", os.path.join(REPO, "data/lafan1_g1/dance1_subject2.npz")), reset_forward="kinematics")
rng = np.random.default_rng(0)
act = wp.array((0.3 * rng.standard_normal((N, 29))).astype(np.float32))
for _ in range(30): env.step(act)
wp.synchronize()
names = ["qpos", "qvel", "ctrl", "time", "qacc_warmstart"]
state = {f: wp.clone(getattr(env.d, f)) for f in names}
extra = {k: wp.clone(getattr(env, k)) for k in ("time_steps", "latch", "push_timer", "act_cur", "act_prev", "rng_ctr", "bin_failed", "cur_failed")}
def restore():
    for f, v in state.items(): wp.copy(getattr(env.d, f), v)
    for k, v in extra.items(): wp.copy(getattr(env, k), v)
def bench(label):
    restore(); env.step(act); wp.synchronize()
    with compat.scoped_capture() as c:
        env.step(act)
    best = 1e9
    for _ in range(3):
        restore(); wp.synchronize(); t0 = time.perf_counter()
        for _ in range(5): wp.capture_launch(c.graph)
        wp.synchronize(); best = min(best, (time.perf_counter() - t0) / 5)
    print(f"{label:50s} {best*1e3:7.2f} ms/control step", flush=True)
    return best
base = bench("default")
bd = env.m.block_dim
print({k: getattr(bd, k) for k in dir(bd) if not k.startswith("_") and isinstance(getattr(bd, k), int)})
for name in ("cholesky_factorize", "cholesky_factorize_solve", "cholesky_solve", "update_gradient_cholesky_blocked", "update_gradient_JTDAJ_sparse", "linesearch_iterative", "update_gradient_grad", "small_cholesky"):
    if not hasattr(bd, name): continue
    b0 = getattr(bd, name)
    for v in (32, 64, 128, 256):
        if v == b0: continue
        setattr(bd, name, v)
        try: bench(f"{name}={v} (default {b0})")
        except Exception as e: print(name, v, "failed:", str(e)[:120])
    setattr(bd, name, b0)
