import warp as wp

# The losses are summed over a tile of elements by every thread block, which then adds its sum to the loss with a
# single atomic operation (instead of one atomic operation, on the same address, per element). The elements of the
# tiles that are out of bounds are zero-padded, and contribute zero to both losses.
LOSS_TILE_ROWS = wp.constant(16)
LOSS_TILE_COLUMNS = wp.constant(64)


@wp.func
def _bce(prediction: wp.float32, target: wp.float32) -> wp.float32:
    return -(target * wp.max(wp.log(prediction), -100.0) + (1.0 - target) * wp.max(wp.log(1.0 - prediction), -100.0))


@wp.func
def _kld(mu: wp.float32, logvar: wp.float32) -> wp.float32:
    return -0.5 * (1.0 + logvar - mu * mu - wp.exp(logvar))


@wp.kernel
def _bce_loss(
    prediction: wp.array2d(dtype=wp.float32),
    target: wp.array2d(dtype=wp.float32),
    loss: wp.array1d(dtype=wp.float32),
):
    """Binary cross-entropy loss function."""
    i, j = wp.tid()
    offset = (i * LOSS_TILE_ROWS, j * LOSS_TILE_COLUMNS)
    prediction_tile = wp.tile_load(prediction, shape=(LOSS_TILE_ROWS, LOSS_TILE_COLUMNS), offset=offset)
    target_tile = wp.tile_load(target, shape=(LOSS_TILE_ROWS, LOSS_TILE_COLUMNS), offset=offset)
    wp.tile_atomic_add(loss, wp.tile_sum(wp.tile_map(_bce, prediction_tile, target_tile)))


@wp.kernel
def _kld_loss(
    mu: wp.array2d(dtype=wp.float32),
    logvar: wp.array2d(dtype=wp.float32),
    loss: wp.array1d(dtype=wp.float32),
):
    """KL divergence loss function."""
    i, j = wp.tid()
    offset = (i * LOSS_TILE_ROWS, j * LOSS_TILE_COLUMNS)
    mu_tile = wp.tile_load(mu, shape=(LOSS_TILE_ROWS, LOSS_TILE_COLUMNS), offset=offset)
    logvar_tile = wp.tile_load(logvar, shape=(LOSS_TILE_ROWS, LOSS_TILE_COLUMNS), offset=offset)
    wp.tile_atomic_add(loss, wp.tile_sum(wp.tile_map(_kld, mu_tile, logvar_tile)))


def launch_losses(reconstruction: wp.array, sample: wp.array, mu: wp.array, logvar: wp.array, loss: wp.array):
    """Add the binary cross-entropy and KL divergence losses to ``loss``."""
    for kernel, inputs in ((_bce_loss, [reconstruction, sample]), (_kld_loss, [mu, logvar])):
        shape = inputs[0].shape
        wp.launch_tiled(
            kernel,
            dim=[(shape[0] + LOSS_TILE_ROWS - 1) // LOSS_TILE_ROWS, (shape[1] + LOSS_TILE_COLUMNS - 1) // LOSS_TILE_COLUMNS],
            inputs=inputs,
            outputs=[loss],
            device=loss.device,
            block_dim=256,
        )


