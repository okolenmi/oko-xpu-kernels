"""Checks for the fused 6-bit dequantizer (work order A1, `temp` home).

This lives in ``temp/sixbit`` while the trainer repository is still in
progress, so the work survives; it is written to move unchanged to
``tests/test_sixbit.py`` once the trainer side settles.  The format is the one
specified in ``B580-diffusion-training/archive/sixbit-kernels-done.md``: two
codes per byte in ``q_lo``, four in ``q_hi``, one fp16 scale per ``group``.

Every comparison is ``torch.equal`` (bit equality); a tolerance is not a pass
here, because one wrong bit in a rebuilt weight is a wrong weight.
"""

import json
import os

import pytest
import torch

from xpu_kernels.triton import sixbit

from reference import reference_dequant

DEVICE = "xpu"

SHAPES = [
    (16, 128),
    (64, 4096),
    (1024, 4096),
    (4096, 4096),
    (14336, 4096),
    (4096, 14336),
    (1152, 1152),
    (128256, 4096),
]
GROUPS = (32, 64, 128)
DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# rows_chunk * K * 4 bytes of float32 reference at a time
REFERENCE_ELEMENTS = 1 << 26


needs_a_device = pytest.mark.skipif(
    not torch.xpu.is_available() or not sixbit.enabled(),
    reason="the 6-bit dequantizer is a Triton kernel: it needs a device and Triton")


# -- inputs ----------------------------------------------------------------

def _generator(seed=0):
    return torch.Generator(device=DEVICE).manual_seed(seed)


def _plant_all_codes(q_lo, q_hi):
    """Put codes 0..63 into row 0, so every comparison sees the whole range."""
    codes = torch.arange(64, device=q_lo.device, dtype=torch.uint8)
    q_lo[0, :32] = (codes[0::2] & 15) | ((codes[1::2] & 15) << 4)
    quads = codes.reshape(16, 4)
    q_hi[0, :16] = (quads[:, 0] | (quads[:, 1] << 2)
                    | (quads[:, 2] << 4) | (quads[:, 3] << 6))


def _random_inputs(n, k, group, seed=0):
    gen = _generator(seed)
    q_lo = torch.randint(0, 256, (n, k // 2), generator=gen, device=DEVICE,
                         dtype=torch.uint8)
    q_hi = torch.randint(0, 256, (n, k // 4), generator=gen, device=DEVICE,
                         dtype=torch.uint8)
    _plant_all_codes(q_lo, q_hi)
    scale = (torch.rand(n, k // group, generator=gen, device=DEVICE) * 0.02).to(torch.float16)
    flat = scale.view(-1)
    flat[::4093] = 0.0                                   # a zero group is legal
    flat[7::4093] = torch.tensor(5.960464477539063e-08, dtype=torch.float16)
    return q_lo, q_hi, scale


def _assert_exact(q_lo, q_hi, scale, group, dtype):
    """The kernel's full output against the reference, in row chunks.

    Chunking keeps the reference's float32 temporaries small on the biggest
    shapes; it is still every row compared, so a wrapped 32-bit offset is not
    hidden.
    """
    got = sixbit.dequant_sixbit(q_lo, q_hi, scale, group, dtype)
    n, k = q_lo.shape[0], q_lo.shape[1] * 2
    rows = max(1, REFERENCE_ELEMENTS // k)
    for start in range(0, n, rows):
        end = min(start + rows, n)
        want = reference_dequant(q_lo[start:end], q_hi[start:end],
                                 scale[start:end], group, dtype)
        assert torch.equal(got[start:end], want), (
            f"rows {start}..{end - 1} differ for {tuple(got.shape)} {dtype} group {group}")
    return got


# -- (a) the golden vector -------------------------------------------------

def _golden():
    path = os.path.join(os.path.dirname(__file__), "fixtures", "sixbit_vector.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    q_lo = torch.tensor(d["q_lo"], dtype=torch.uint8, device=DEVICE)
    q_hi = torch.tensor(d["q_hi"], dtype=torch.uint8, device=DEVICE)
    scale = torch.tensor(d["scale_bits"], dtype=torch.int64).to(torch.uint16)
    scale = scale.view(torch.float16).to(DEVICE)
    return q_lo, q_hi, scale, d


@needs_a_device
@pytest.mark.parametrize("dtype,key", [
    (torch.float32, "dequant_float32"),
    (torch.bfloat16, "dequant_bfloat16"),
])
def test_the_golden_vector_is_reproduced_exactly(dtype, key):
    q_lo, q_hi, scale, d = _golden()
    want = torch.tensor(d[key], dtype=torch.float64).to(dtype).to(DEVICE)
    got = sixbit.dequant_sixbit(q_lo, q_hi, scale, d["group"], dtype)
    assert torch.equal(got, want)


# -- (b) random shapes, every group and dtype ------------------------------

@needs_a_device
@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_random_shapes_are_exact(shape, group, dtype):
    n, k = shape
    q_lo, q_hi, scale = _random_inputs(n, k, group)
    _assert_exact(q_lo, q_hi, scale, group, dtype)


@needs_a_device
def test_the_largest_weight_more_than_2_31_elements():
    # 524304 * 4096 = 2,147,549,184 elements: a 32-bit offset wraps in the last
    # rows, so this is the only shape that proves the offsets are 64-bit.
    n, k, group = 524304, 4096, 32
    try:
        q_lo, q_hi, scale = _random_inputs(n, k, group)
        _assert_exact(q_lo, q_hi, scale, group, torch.bfloat16)
    except torch.OutOfMemoryError as exc:
        print(f"\nnote: skipped the 2^31-element shape, the card cannot hold it: {exc}")
        pytest.skip("not enough device memory for the 2^31-element shape")


# -- (c) usable ------------------------------------------------------------

@needs_a_device
def test_usable_accepts_an_xpu_uint8_tensor():
    q_lo = torch.zeros(4, 128, dtype=torch.uint8, device=DEVICE)
    assert sixbit.usable(q_lo) is True


def test_usable_rejects_a_cpu_tensor():
    assert sixbit.usable(torch.zeros(4, 128, dtype=torch.uint8)) is False


@needs_a_device
def test_usable_rejects_a_non_contiguous_tensor():
    q_lo = torch.zeros(8, 8, dtype=torch.uint8, device=DEVICE).t()
    assert not q_lo.is_contiguous()
    assert sixbit.usable(q_lo) is False


@needs_a_device
def test_usable_rejects_the_wrong_dtype():
    assert sixbit.usable(torch.zeros(4, 128, dtype=torch.int8, device=DEVICE)) is False


@needs_a_device
def test_usable_never_raises():
    for value in (None, 1, "q_lo", torch.zeros(4, dtype=torch.float32, device=DEVICE)):
        assert sixbit.usable(value) is False


# -- (d) no scratch, no host synchronisation -------------------------------

@needs_a_device
def test_the_only_allocation_is_the_output():
    q_lo, q_hi, scale = _random_inputs(512, 4096, 32)
    sixbit.dequant_sixbit(q_lo, q_hi, scale, 32, torch.bfloat16)  # compile, latch the gate
    torch.xpu.synchronize()
    torch.xpu.empty_cache()
    before = torch.xpu.memory_allocated()
    out = sixbit.dequant_sixbit(q_lo, q_hi, scale, 32, torch.bfloat16)
    grown = torch.xpu.memory_allocated() - before
    assert grown == out.nbytes, f"the kernel allocated {grown} bytes, the output is {out.nbytes}"


@needs_a_device
def test_the_kernel_is_capturable_in_a_device_graph():
    # A capture fails on a host synchronisation; the gate is latched above the
    # capture, which is where a first call would otherwise synchronise.
    q_lo, q_hi, scale = _random_inputs(64, 1024, 32)
    sixbit.dequant_sixbit(q_lo, q_hi, scale, 32, torch.bfloat16)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        out = sixbit.dequant_sixbit(q_lo, q_hi, scale, 32, torch.bfloat16)
    graph.replay()
    torch.xpu.synchronize()
    want = reference_dequant(q_lo, q_hi, scale, 32, torch.bfloat16)
    assert torch.equal(out, want)
