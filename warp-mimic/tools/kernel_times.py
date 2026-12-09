"""Per-kernel GPU times of one eager WarpMimic learner phase (Warp's timing API; cuBLASLt GEMMs are timed with events
around each linalg.gemm call).

    .venv-warp/bin/python tools/kernel_times.py policy|wm|critic|collect
"""

import collections
import os
import sys
import tempfile

import warp as wp
from warp_nn import linalg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "xmimic"))
from xmimic.config import parse_args  # noqa: E402


def main():
    phase = sys.argv[1]
    cfg = parse_args(sys.argv[2:] + ["--log_dir", tempfile.mkdtemp(prefix="warpmimic_")])
    wp.config.quiet = True
    wp.init()
    from warpmimic.trainer import WarpMimic

    tr = WarpMimic(cfg)
    dev = tr.dev
    g = tr.capture("collect", tr.collect_step)
    for _ in range(200):
        wp.capture_launch(g)
    tr.learn()
    wp.synchronize_device(dev)
    fn = {"policy": tr.policy_update, "wm": lambda: tr.wm_update(0), "critic": tr.critic_fit, "collect": tr.collect_step}[phase]
    # wrap linalg.gemm with events
    orig = linalg.gemm
    gemm_events = []

    def timed_gemm(a, b, out=None, **kw):
        e0, e1 = wp.Event(device=dev, enable_timing=True), wp.Event(device=dev, enable_timing=True)
        wp.record_event(e0)
        r = orig(a, b, out, **kw)
        wp.record_event(e1)
        shape = (tuple(a.shape), tuple(b.shape), kw.get("trans_a", False), kw.get("trans_b", False), "act" if kw.get("activation") else "")
        gemm_events.append((shape, e0, e1))
        return r

    fn()
    wp.synchronize_device(dev)
    linalg.gemm = timed_gemm  # warpmimic.nn calls it through the module attribute
    wp.timing_begin(cuda_filter=wp.TIMING_KERNEL | wp.TIMING_MEMSET | wp.TIMING_MEMCPY)
    e0, e1 = wp.Event(device=dev, enable_timing=True), wp.Event(device=dev, enable_timing=True)
    wp.record_event(e0)
    fn()
    wp.record_event(e1)
    wp.synchronize_device(dev)
    res = wp.timing_end()
    total = wp.get_event_elapsed_time(e0, e1)
    agg = collections.defaultdict(lambda: [0.0, 0])
    for r in res:
        k = r.name.split("_locals")[0][:60]
        agg[k][0] += r.elapsed
        agg[k][1] += 1
    gagg = collections.defaultdict(lambda: [0.0, 0])
    for shape, a, b in gemm_events:
        gagg[shape][0] += wp.get_event_elapsed_time(a, b)
        gagg[shape][1] += 1
    gt = sum(v[0] for v in gagg.values())
    kt = sum(v[0] for v in agg.values())
    print(f"{phase}: total {total:.2f} ms (eager), GEMM calls {gt:.2f} ms (incl. activation kernels), Warp kernels/memsets {kt:.2f} ms")
    for k, (t, n) in sorted(agg.items(), key=lambda x: -x[1][0])[:25]:
        print(f"  {t:8.2f} ms  {n:5d}x  {k}")
    print("GEMMs:")
    for k, (t, n) in sorted(gagg.items(), key=lambda x: -x[1][0])[:20]:
        print(f"  {t:8.2f} ms  {n:5d}x  {k}")


if __name__ == "__main__":
    main()
