"""The imagined return, with the 32-step survival product unrolled so that Warp differentiates it exactly."""

import warp as wp

wp.set_module_options({"max_unroll": 64})


@wp.kernel
def k_im_return(r: wp.array2d(dtype=float), d: wp.array2d(dtype=float), v_boot: wp.array2d(dtype=float), gamma: float,
                inv_b: float, loss: wp.array(dtype=float), stats: wp.array(dtype=float)):  # fmt: skip
    """J = sum_t gamma^t c_t r_t + gamma^H alive_H V(S_H), c_t the survival before step t; loss = -mean J."""
    b = wp.tid()
    alive = float(1.0)
    J = float(0.0)
    disc = float(1.0)
    ir = float(0.0)
    for t in range(32):
        J = J + disc * alive * r[t, b]
        ir = ir + alive * r[t, b]
        alive = alive * (1.0 - d[t, b])
        disc = disc * gamma
    J = J + disc * alive * v_boot[b, 0]
    wp.atomic_add(loss, 0, -J * inv_b)
    wp.atomic_add(stats, 0, ir)
    wp.atomic_add(stats, 1, alive)
