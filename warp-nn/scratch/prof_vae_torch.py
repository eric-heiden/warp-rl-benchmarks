import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("VAE_BATCH", "1024")
import bench_vae as bv
print(bv.time_torch(reps=1))
