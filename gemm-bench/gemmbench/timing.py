# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Timing of GPU work replayed from CUDA graphs, and the GPU and host description of a machine."""

from __future__ import annotations

import os
import platform
import statistics
import time

import torch


def warm(fn, seconds: float = 0.3) -> None:
    """Run ``fn`` for a while so that the GPU reaches its boost clock."""
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        fn()
        torch.cuda.synchronize()


def graph_us(fn, per: int = 20, reps: int = 7, warm_s: float = 0.3) -> dict:
    """Microseconds per call of ``fn`` captured ``per`` times in one CUDA graph: median and minimum over ``reps``
    replays. Captures the launches only, so host overhead (Python, ctypes) is excluded, as in a graph-captured
    training step."""
    warm(fn, warm_s)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(per):
            fn()
    g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / per * 1e6)
    del g
    return {"us": statistics.median(times), "us_min": min(times)}


def event_us(fn, reps: int = 3, warm_s: float = 0.0) -> dict:
    """Microseconds per call of a long-running ``fn`` (milliseconds or more) with CUDA events, no graph."""
    if warm_s:
        warm(fn, warm_s)
    else:
        fn()
        torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1e3)
    return {"us": statistics.median(times), "us_min": min(times)}


def machine() -> dict:
    """GPU, driver and host CPU of this machine (no host names)."""
    p = torch.cuda.get_device_properties(0)
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except OSError:
        pass
    return {
        "gpu": p.name,
        "sm": f"{p.major}{p.minor}",
        "sms": p.multi_processor_count,
        "gpu_mem_gb": round(p.total_memory / 2**30, 1),
        "cpu": cpu,
        "cpus": os.cpu_count(),
        "os": platform.system(),
        "torch": torch.__version__,
    }
