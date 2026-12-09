import sys, time, numpy as np, warp as wp
sys.path.insert(0, ".")
wp.config.quiet = True
import warpsac.nets as nets
def t(fn, reps=20):
    fn(); wp.synchronize()
    with wp.ScopedCapture() as c:
        for _ in range(reps): fn()
    wp.capture_launch(c.graph); wp.synchronize(); t0 = time.perf_counter()
    for _ in range(10): wp.capture_launch(c.graph)
    wp.synchronize(); return (time.perf_counter() - t0) / 10 / reps * 1e6
B, E = 8192, 2
for F in (768, 384, 192, 512, 256, 128):
    rows = E * B
    z = wp.array(np.random.randn(rows, F).astype(np.float32)); h = wp.empty_like(z); dh = wp.array(np.random.randn(rows, F).astype(np.float32))
    p = lambda: wp.array(np.random.rand(E, F).astype(np.float32))
    bias, g, be = p(), p(), p(); db, dg, dbe = p(), p(), p()
    mean, rstd = wp.zeros(rows), wp.zeros(rows)
    res = []
    for BD in (32, 64, 128, 256):
        if F / BD > 24 or F < BD:
            continue
        fwd, bwd, _ = nets._ln_silu_kernels(F, BD)
        tf = t(lambda: wp.launch_tiled(fwd, dim=[rows], inputs=[z, bias, g, be, B], outputs=[h, mean, rstd], block_dim=BD))
        rpb = nets._rows_per_block(B)
        tb = t(lambda: wp.launch_tiled(bwd, dim=[rows // rpb], inputs=[z, bias, g, be, mean, rstd, B, rpb, 1], outputs=[dh, db, dg, dbe], block_dim=BD))
        res.append(f"BD={BD:3d}: fwd {tf:6.1f} bwd {tb:6.1f}")
    mb = rows * F * 4 / 1e6
    print(f"F={F:4d} ({mb:5.1f} MB/array): " + " | ".join(res), flush=True)
