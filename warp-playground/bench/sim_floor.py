"""Measure raw MJWarp step time (graph-captured) for a playground env model."""
import sys, time
import os
import warp as wp
from wpg import compat
if os.environ.get('PDL'): compat.set_pdl(True)
import mujoco_warp as mjw
from mujoco_playground._src.rl import env_registry

env_id = sys.argv[1] if len(sys.argv) > 1 else "CartpoleBalance"
nworld = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
import json as _json
kw = _json.loads(os.environ.get("ENV_KW", "{}"))
env = env_registry.get(env_id).env_builder(nworld=nworld, **kw)
print("control dt", env.device_layer.control_timestep, "substeps", round(env.device_layer.control_timestep / env.device_layer.sim._mj_model.opt.timestep))
mm = env.device_layer.sim._mj_model
print("nbody", mm.nbody, "ngeom", mm.ngeom, "njnt", mm.njnt, "cone", mm.opt.cone, "solver", mm.opt.solver, "iters", mm.opt.iterations, "ls", mm.opt.ls_iterations)
sim = env.device_layer.sim
mjm = sim._mj_model
print("warp", wp.__version__, "nq", mjm.nq, "nv", mjm.nv, "nu", mjm.nu, "integrator", mjm.opt.integrator, "dt", mjm.opt.timestep,
      "nconmax", sim._nconmax, "njmax", sim._njmax)
m = sim.warp_model; d = sim.warp_data
mjw.step(m, d); wp.synchronize()
with wp.ScopedCapture() as cap:
    mjw.step(m, d)
for _ in range(10): wp.capture_launch(cap.graph)
wp.synchronize()
best = 1e9
for _ in range(5):
    t0 = time.perf_counter()
    for _ in range(200): wp.capture_launch(cap.graph)
    wp.synchronize(); best = min(best, (time.perf_counter() - t0) / 200)
print(f"{env_id} nworld={nworld} mjw.step graph: {best*1e6:.1f} us/step")
