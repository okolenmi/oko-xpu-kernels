"""Timing for the fused 6-bit linear against the dequantize-then-matmul path.

The four layer shapes and 1, 4 and 16 activation rows,
in bfloat16, the dtype the trainer decodes in.  The rate is the fused
kernel's weight traffic -- ``N*K*(6/8 + 2/group)`` bytes, the two planes and
one fp16 scale per group -- divided by its time.

The two paths are timed in the same loop, one after the other, because this
card's clock is not locked and blocks timed apart drift against each other.

    PYTHONPATH=python /home/okolenmi/comfy/venv/bin/python debug/bench_linear_sixbit.py
"""

import os
import statistics
import sys

import torch
import torch.nn.functional as F

from xpu_kernels.triton import sixbit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from _sixbit_reference import random_planes  # noqa: E402

GROUP = 32
DTYPE = torch.bfloat16
SHAPES = ((4096, 4096), (1024, 4096), (14336, 4096), (4096, 14336))
ROWS = (1, 4, 16)
RUNS = 50
WARMUP = 10


def timed_pair(fused, dense):
    """``(fused_ms, dense_ms)``: medians, interleaved run by run."""
    for _ in range(WARMUP):
        fused()
        dense()
    torch.xpu.synchronize()
    times = {"fused": [], "dense": []}
    for _ in range(RUNS):
        for name, function in (("fused", fused), ("dense", dense)):
            start, end = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
            start.record()
            function()
            end.record()
            times[name].append((start, end))
    torch.xpu.synchronize()
    return tuple(statistics.median(start.elapsed_time(end) for start, end in times[name])
                 for name in ("fused", "dense"))


def main():
    print(f"group {GROUP}, out {DTYPE}, median of {RUNS} interleaved runs after {WARMUP} warm-up")
    print(f"{'N x K':>13} {'M':>3} {'fused ms':>9} {'dense ms':>9} {'speedup':>8} {'GB/s':>7}")
    for n, k in SHAPES:
        q_lo, q_hi, scale = random_planes(n, k, GROUP)
        for rows in ROWS:
            x = torch.randn(rows, k, generator=torch.Generator(device="xpu").manual_seed(0),
                            device="xpu", dtype=DTYPE)
            fused, dense = timed_pair(
                lambda: sixbit.linear_sixbit(x, q_lo, q_hi, scale, None, GROUP),
                lambda: F.linear(x, sixbit.dequant_sixbit(q_lo, q_hi, scale, GROUP, DTYPE)))
            rate = n * k * (0.75 + 2 / GROUP) / fused / 1e6
            print(f"{n:5d} x{k:>6} {rows:>3} {fused:9.3f} {dense:9.3f} {dense / fused:7.2f}x {rate:7.1f}")


if __name__ == "__main__":
    main()
