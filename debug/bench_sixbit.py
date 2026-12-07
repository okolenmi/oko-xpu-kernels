"""Timing for the fused 6-bit dequantizer against the torch chain and NF4.

`(4096, 14336)`, group 32, bfloat16 output, warm-up then
the median of at least 50 synchronized runs.  NF4 is timed on the same number
of parameters, because its kernel is the one this one is compared to; its
codebook is built once, outside the timed region, which is how a trainer
holding a frozen base would use it (passing it in is part of `dequant_nf4`).

    PYTHONPATH=python /home/okolenmi/comfy/venv/bin/python debug/bench_sixbit.py
"""

import os
import statistics
import sys

import torch

from xpu_kernels.triton import nf4, sixbit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from _sixbit_reference import reference_dequant  # noqa: E402

SHAPE = (4096, 14336)
GROUP = 32
DTYPE = torch.bfloat16
RUNS = 50
WARMUP = 30


def timed(function):
    for _ in range(WARMUP):
        function()
    torch.xpu.synchronize()
    events = [(torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True))
              for _ in range(RUNS)]
    for start, end in events:
        start.record()
        function()
        end.record()
    torch.xpu.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in events)


def per_100m(ms, parameters):
    return ms * 100e6 / parameters


def main():
    n, k = SHAPE
    parameters = n * k
    gen = torch.Generator(device="xpu").manual_seed(0)
    q_lo = torch.randint(0, 256, (n, k // 2), generator=gen, device="xpu",
                         dtype=torch.uint8)
    q_hi = torch.randint(0, 256, (n, k // 4), generator=gen, device="xpu",
                         dtype=torch.uint8)
    scale = (torch.rand(n, k // GROUP, generator=gen, device="xpu") * 0.02).to(torch.float16)
    packed = torch.randint(0, 256, (parameters // 2,), generator=gen, device="xpu",
                           dtype=torch.uint8)
    absmax = torch.rand(parameters // 64, generator=gen, device="xpu") * 0.02 + 1e-4
    codebook = nf4.codebook("xpu")

    kernel = timed(lambda: sixbit.dequant_sixbit(q_lo, q_hi, scale, GROUP, DTYPE))
    chain = timed(lambda: reference_dequant(q_lo, q_hi, scale, GROUP, DTYPE))
    nf4_ms = timed(lambda: nf4.dequant_nf4(packed, absmax, codebook))
    six_bytes = (q_lo.numel() + q_hi.numel() + scale.numel() * 2
                 + parameters * 2)
    print(f"shape {SHAPE}, group {GROUP}, out {DTYPE}, "
          f"median of {RUNS} runs after {WARMUP} warm-up")
    print(f"  6-bit kernel : {kernel:8.3f} ms  "
          f"{per_100m(kernel, parameters):8.3f} ms/100M  "
          f"{six_bytes / kernel / 1e6:7.1f} GB/s")
    print(f"  6-bit chain  : {chain:8.3f} ms  "
          f"{per_100m(chain, parameters):8.3f} ms/100M  "
          f"({chain / kernel:.1f}x the kernel)")
    print(f"  NF4 kernel   : {nf4_ms:8.3f} ms  "
          f"{per_100m(nf4_ms, parameters):8.3f} ms/100M  "
          f"({per_100m(kernel, parameters) / per_100m(nf4_ms, parameters):.2f}x the NF4 time)")


if __name__ == "__main__":
    main()
