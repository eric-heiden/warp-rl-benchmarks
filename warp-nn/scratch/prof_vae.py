import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("VAE_BATCH", "1024")
import bench_vae as bv
import warp as wp
step = bv.warp_step_fn(True)
step(); step(); wp.synchronize()
with wp.ScopedCapture() as c:
    step()
for _ in range(50): wp.capture_launch(c.graph)
wp.synchronize()
