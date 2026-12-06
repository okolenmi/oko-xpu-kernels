"""The ``sixbit`` part for the trainer's ``tests/check_card.py`` (work order B1).

Kept in ``temp/sixbit`` while the trainer repository is in progress.  To land
it, copy everything above ``main()`` into ``tests/check_card.py`` (changing
``from tests.support`` to ``from .support``) and add ``"sixbit": sixbit`` to
``PARTS`` -- not to ``DEFAULT``; the owner names it.

What it checks on the card: the kernel backend builds, its dequantization is
bit-identical to the torch chain for the three real layer shapes in bf16 and
fp32, ``SixbitLinear`` agrees between the two backends over 64 activation rows,
and the 128256 x 4096 language-model head agrees on its last rows (where a
32-bit row offset would wrap).  It prints the dequantization time of one
14336 x 4096 weight as notes, not as checks.
"""

from __future__ import annotations

import statistics

import torch
import torch.nn as nn

from families.general.quantize.sixbit import SixbitLinear
from families.general.quantize.sixbit_backends import make_sixbit_backend
from tests.support import card, check, run

DEVICE = card()

GROUP = 32
LAYERS = ((4096, 1024), (4096, 14336), (14336, 4096))
HEAD = (128256, 4096)
ROWS = 64


def linear(in_features, out_features):
    """A seeded linear on the card, the seed a function of the shape so a rerun is the same."""
    torch.manual_seed(in_features * 10_000 + out_features)
    return nn.Linear(in_features, out_features).to(DEVICE)


def timed(function, runs=20, warmup=3):
    for _ in range(warmup):
        function()
    torch.xpu.synchronize()
    events = [(torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)) for _ in range(runs)]
    for start, end in events:
        start.record()
        function()
        end.record()
    torch.xpu.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in events)


def dequantization(kernel, torch_backend):
    """The kernel against the chain, for every layer shape, in bf16 and fp32."""
    for in_features, out_features in LAYERS:
        stored = torch_backend.quantize(linear(in_features, out_features).weight, GROUP)
        for dtype in (torch.bfloat16, torch.float32):
            want = torch_backend.dequant(*stored, GROUP, dtype)
            got = kernel.dequant(*stored, GROUP, dtype)
            check(torch.equal(got, want), f"dequantize {out_features}x{in_features} {dtype} equals the torch chain")


def module(kernel, torch_backend):
    """``SixbitLinear`` with the kernel against the same module with the chain, 64 rows."""
    original = linear(4096, 1024)
    x = torch.randn(ROWS, 4096, device=DEVICE).to(torch.bfloat16)
    fused = SixbitLinear(original, kernel)
    eager = SixbitLinear(original, torch_backend)
    check(torch.equal(fused(x), eager(x)), f"SixbitLinear over {ROWS} activation rows equals the torch backend")


def head(kernel, torch_backend):
    """The language-model head; its last rows are where a wrapped 32-bit row offset would show."""
    out_features, in_features = HEAD
    weight = torch.randn(out_features, in_features, device=DEVICE).to(torch.bfloat16)
    stored = torch_backend.quantize(weight, GROUP)
    del weight
    want = torch_backend.dequant(*(t[-16:] for t in stored), GROUP, torch.bfloat16)
    got = kernel.dequant(*stored, GROUP, torch.bfloat16)
    check(torch.equal(got[-16:], want), f"the {out_features}x{in_features} head's last 16 rows equal the torch chain")


def notes(torch_backend, kernel):
    """One dequantization of a 14336 x 4096 weight for each backend, printed as a note."""
    stored = torch_backend.quantize(linear(4096, 14336).weight, GROUP)
    chain = timed(lambda: torch_backend.dequant(*stored, GROUP, torch.bfloat16))
    fused = timed(lambda: kernel.dequant(*stored, GROUP, torch.bfloat16))
    print(f"  note dequantize 14336x4096 bf16: torch {chain:.3f} ms, kernel {fused:.3f} ms")


def sixbit():
    """The fused 6-bit kernel against the torch chain on the card (a backend that cannot build reports why)."""
    kernel = make_sixbit_backend("xpu_kernels", DEVICE)
    torch_backend = make_sixbit_backend("torch", DEVICE)
    dequantization(kernel, torch_backend)
    module(kernel, torch_backend)
    head(kernel, torch_backend)
    notes(torch_backend, kernel)


def main():
    if DEVICE is None:
        print("no card here (no XPU, or TESTS_CARD=off): skipped")
        return
    print(f"device: {DEVICE}; parts: sixbit")
    run(sixbit)


if __name__ == "__main__":
    main()
