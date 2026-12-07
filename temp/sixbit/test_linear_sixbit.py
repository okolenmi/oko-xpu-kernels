"""Checks for the fused 6-bit linear (work order C1, `temp` home).

`linear_sixbit` accepts up to 16 activation rows but fuses only 1-8 of them:
while a model decodes it multiplies one token, or a handful, against each
weight, and rebuilding the dense weight for that write is the cost this kernel
removes.  Above 8 rows the entry point runs the dequantize-then-matmul path
(measured parity at best, and slower on the smallest layer), so the 16-row
cases here check that path rather than the kernel.

The criterion is not bit equality: a matmul's reduction order is not fixed, so
the kernel is compared with the float32 target, and its error must stay within
1.5x the error of the same-dtype dequantize-then-matmul path.
"""

import pytest
import torch
import torch.nn.functional as F

from xpu_kernels.triton import sixbit

from reference import random_planes, reference_dequant

DEVICE = "xpu"
GROUP = 32
SHAPES = ((4096, 4096), (1024, 4096), (14336, 4096), (4096, 14336))
ROWS = (1, 2, 3, 4, 8, 16)
DTYPES = (torch.bfloat16, torch.float16)

needs_a_device = pytest.mark.skipif(
    not torch.xpu.is_available() or not sixbit.enabled(),
    reason="the 6-bit linear is a Triton kernel: it needs a device and Triton")


def _inputs(shape, rows, dtype, bias):
    n, k = shape
    q_lo, q_hi, scale = random_planes(n, k, GROUP)
    x = torch.randn(rows, k, device=DEVICE).to(dtype)
    b = torch.randn(n, device=DEVICE).to(dtype) if bias else None
    return q_lo, q_hi, scale, x, b


def _relative(got, target):
    return ((got.float() - target).norm() / target.norm()).item()


@needs_a_device
@pytest.mark.parametrize("bias", (False, True))
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("shape", SHAPES)
def test_linear_is_as_accurate_as_the_dense_path(shape, rows, dtype, bias):
    q_lo, q_hi, scale, x, b = _inputs(shape, rows, dtype, bias)
    n = shape[0]
    target = F.linear(x.float(), reference_dequant(q_lo, q_hi, scale, GROUP, torch.float32),
                      None if b is None else b.float())
    got = sixbit.linear_sixbit(x, q_lo, q_hi, scale, b, GROUP)
    assert got.shape == (rows, n) and got.dtype == dtype
    dense = F.linear(x, reference_dequant(q_lo, q_hi, scale, GROUP, dtype), b)
    error, dense_error = _relative(got, target), _relative(dense, target)
    assert error <= 1e-2 and error <= 1.5 * dense_error, (
        f"{shape} rows {rows} {dtype} bias {bias}: error {error:.2e} "
        f"against dense {dense_error:.2e}")


@needs_a_device
def test_a_three_dimensional_input_keeps_its_shape():
    n, k = 1024, 4096
    q_lo, q_hi, scale = random_planes(n, k, GROUP)
    x = torch.randn(2, 8, k, device=DEVICE).to(torch.bfloat16)
    got = sixbit.linear_sixbit(x, q_lo, q_hi, scale, None, GROUP)
    assert got.shape == (2, 8, n) and got.dtype == torch.bfloat16
    target = F.linear(x.float(), reference_dequant(q_lo, q_hi, scale, GROUP, torch.float32))
    assert _relative(got, target) <= 1e-2


@needs_a_device
def test_more_than_sixteen_rows_is_a_caller_error():
    q_lo, q_hi, scale = random_planes(1024, 4096, GROUP)
    x = torch.randn(17, 4096, device=DEVICE).to(torch.bfloat16)
    with pytest.raises(ValueError):
        sixbit.linear_sixbit(x, q_lo, q_hi, scale, None, GROUP)
