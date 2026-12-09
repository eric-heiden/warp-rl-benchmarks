"""Optional Warp features: capture arenas and programmatic dependent launch.

The measurements in the report used a Warp build (``eric/warp-tensor``, see ``../warp``) with two extras:

* ``wp.ScopedCapture(static_alloc=True)`` (capture arenas): allocations made while capturing come from an arena that
  stays alive with the graph. MuJoCo Warp's ``forward`` allocates temporaries, and CUDA does not allow memory-allocation
  nodes inside the conditional bodies of ``wp.capture_if``, so an env that calls ``forward`` after a masked reset needs
  arenas to keep that ``forward`` conditional.
* ``wp.config.enable_pdl`` (programmatic dependent launch on sm_90 and newer).

With a released ``warp-lang`` both are missing; the code then captures plainly and runs the post-reset ``forward``
on every step (``conditional_alloc`` is ``False``), which gives the same results and costs one ``forward`` per step.
"""

from __future__ import annotations

import inspect
import warnings

import warp as wp

HAS_CAPTURE_ARENAS = "static_alloc" in inspect.signature(wp.ScopedCapture.__init__).parameters
"""Whether this Warp build has capture arenas (``wp.ScopedCapture(static_alloc=True)``)."""

HAS_PDL = hasattr(wp.config, "enable_pdl")
"""Whether this Warp build can launch kernels with programmatic dependent launch."""


def scoped_capture(**kwargs) -> wp.ScopedCapture:
    """``wp.ScopedCapture`` with capture arenas when the Warp build has them."""
    if HAS_CAPTURE_ARENAS:
        kwargs.setdefault("static_alloc", True)
    return wp.ScopedCapture(**kwargs)


def set_pdl(enable: bool) -> bool:
    """Turn programmatic dependent launch on or off; returns whether it is on."""
    if HAS_PDL:
        wp.config.enable_pdl = enable
        return enable
    if enable:
        warnings.warn("This Warp build has no programmatic dependent launch; --pdl is ignored", stacklevel=2)
    return False


def capture_if_alloc(condition: wp.array, on_true) -> None:
    """``wp.capture_if(condition, on_true)`` for a body that may allocate memory (e.g. MuJoCo Warp's ``forward``).

    Without capture arenas the body runs unconditionally while capturing, which is correct for bodies that act only on
    masked environments (or recompute state that is current anyway). Outside capture it stays conditional.
    """
    if HAS_CAPTURE_ARENAS or not wp.get_device().is_capturing:
        wp.capture_if(condition, on_true=on_true)
    else:
        on_true()
