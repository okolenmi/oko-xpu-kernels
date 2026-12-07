"""A fused 6-bit weight dequantizer: packed codes + per-group scales -> dense.

The format stores a signed 6-bit code per weight in two planes: ``q_lo`` holds
the low four bits of two neighbours (the even column in the low nibble) and
``q_hi`` the high two bits of four neighbours (column ``4j + i`` at bits
``2i..2i+1``).  One fp16 scale per ``group`` columns rescales the code into the
weight: ``value = (code - 32) * scale``, computed in fp32 and cast once.

The point is the same as the NF4 kernel's: the dequantization runs on every
forward, and the obvious torch chain materializes the unpacked indices, their
float32 form and the repeated scale -- several times the bytes of the code
being read, and a scratch peak larger than the bf16 weight the format
replaces.  This kernel reads the two planes once, does the arithmetic in
registers, and writes the output; there is no other allocation, so it is safe
inside a device-graph capture.

The multiplication is ``float32(code - 32) * float32(scale)`` and the store is
the single cast to the output dtype, exactly as the torch chain does it: doing
the product in the output dtype would be off by a bit in places, and the gate
compares bit for bit.
"""

from __future__ import annotations

import logging

import torch

from ._gate import ACCELERATORS, Gate, probe_device

log = logging.getLogger(__name__)

__all__ = ["dequant_sixbit", "enabled", "gates", "linear_sixbit",
           "reference_dequant", "reference_linear", "set_reference", "usable"]

#: Group sizes the format is built for: a scale per this many columns.
GROUPS = (32, 64, 128)

#: Columns per program.  A multiple of every group size and of 4, so a tile
#: never straddles a scale change or splits a packed byte's neighbourhood.
TILE = 1024

#: Output columns per program for the fused linear's per-row reduction, and the
#: K tile it walks.  ``BLOCK_K`` is a multiple of every group size, so one
#: scale tile broadcasts to it without crossing a group boundary.
BLOCK_N = 32
BLOCK_K = 256

#: Rows at or below this take the fused reduction.  Measured on the B580: the
#: reduction wins by 1.3-4.5x up to 8 rows; from 9 rows the matrix-unit
#: alternative is only at parity on big layers and 3x slower on the smallest
#: (1024x4096), so above this row count the dequantize-then-matmul path is the
#: faster one and :func:`linear_sixbit` runs that instead.
GEMV_ROWS = 8

#: ``linear_sixbit`` accepts at most this many activation rows (decoding).  It
#: is the fused reduction below :data:`GEMV_ROWS` and the dequantize path above.
MAX_ROWS = 16

NUM_WARPS = 4

#: Budget on the fused linear's relative L2 error.  A matmul's reduction order
#: is not the dense path's, so bitwise equality is not attainable; a wrong
#: formula or a missing mask is off by 1e-1, while bf16/fp16 rounding of the
#: same arithmetic is a few 1e-3.
REL_LINEAR = 1e-2

#: Output dtype as a compile-time branch: fp32, bf16, fp16.
_OUT = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}

_kernel = None
_gemv = None
_triton = None
_import_error = None
_logged = False

try:
    import triton
    import triton.language as tl

    _triton = triton

    @triton.jit
    def _sixbit_dequant_kernel(
        q_lo_ptr, q_hi_ptr, scale_ptr, out_ptr,
        n_cols,
        blocks_per_row,
        GROUP: tl.constexpr,
        OUT: tl.constexpr,
        TILE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row = (pid // blocks_per_row).to(tl.int64)
        block = pid % blocks_per_row
        offs = block * TILE + tl.arange(0, TILE)
        mask = offs < n_cols
        # A 64-bit linear element index: the largest weight has more than 2^31
        # elements, and a 32-bit offset wraps silently in its last rows.  Every
        # plane's index is this one divided by its packing (K is a multiple of
        # the group, so a row never splits one of these divisions).
        lin = row * n_cols.to(tl.int64) + offs.to(tl.int64)

        lo_byte = tl.load(q_lo_ptr + (lin >> 1), mask=mask, other=0)
        low = (lo_byte.to(tl.int32) >> (4 * (offs & 1))) & 15

        hi_byte = tl.load(q_hi_ptr + (lin >> 2), mask=mask, other=0)
        high = (hi_byte.to(tl.int32) >> (2 * (offs & 3))) & 3

        scale = tl.load(scale_ptr + lin // GROUP, mask=mask,
                        other=0.0).to(tl.float32)
        value = ((low | (high << 4)).to(tl.float32) - 32.0) * scale

        out_off = out_ptr + lin
        if OUT == 0:
            tl.store(out_off, value, mask=mask)
        elif OUT == 1:
            tl.store(out_off, value.to(tl.bfloat16), mask=mask)
        else:
            tl.store(out_off, value.to(tl.float16), mask=mask)

    _kernel = _sixbit_dequant_kernel

    @triton.jit
    def _packed_tile(
        q_lo_ptr, q_hi_ptr, scale_ptr, col_lo, col_hi, col_scale,
        k0, k_cols, mask_n,
        GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One ``[BLOCK_N, BLOCK_K]`` weight tile, unpacked from the planes.

        The three planes are read at their true byte width: the last axis is a
        plain ``arange``, which the backend vectorises.  Indexing the packed
        byte with ``k >> 1`` instead makes every element its own byte gather
        (one load per element, two or four per byte) and costs 4-6x.
        """
        jl = k0 // 2 + tl.arange(0, BLOCK_K // 2)
        jh = k0 // 4 + tl.arange(0, BLOCK_K // 4)
        js = k0 // GROUP + tl.arange(0, BLOCK_K // GROUP)
        lo = tl.load(q_lo_ptr + col_lo[:, None] + jl[None, :],
                     mask=(jl[None, :] < k_cols // 2) & mask_n[:, None],
                     other=0).to(tl.int32)
        hi = tl.load(q_hi_ptr + col_hi[:, None] + jh[None, :],
                     mask=(jh[None, :] < k_cols // 4) & mask_n[:, None],
                     other=0).to(tl.int32)
        plane_scale = tl.load(scale_ptr + col_scale[:, None] + js[None, :],
                              mask=(js[None, :] < k_cols // GROUP) & mask_n[:, None],
                              other=0.0).to(tl.float32)
        # The two nibbles of a q_lo byte are consecutive K; likewise the four
        # 2-bit fields of a q_hi byte.  ``interleave`` puts them back in K order.
        low = tl.interleave(lo & 15, lo >> 4)
        h02 = tl.interleave(hi & 3, (hi >> 4) & 3)
        h13 = tl.interleave((hi >> 2) & 3, (hi >> 6) & 3)
        high = tl.interleave(h02, h13)
        scale = tl.reshape(
            tl.broadcast_to(plane_scale[:, :, None],
                            (BLOCK_N, BLOCK_K // GROUP, GROUP)),
            (BLOCK_N, BLOCK_K))
        return ((low | (high << 4)).to(tl.float32) - 32.0) * scale

    @triton.jit
    def _sixbit_linear_gemv(
        x_ptr, q_lo_ptr, q_hi_ptr, scale_ptr, bias_ptr, out_ptr,
        k_cols, n_out, n_rows,
        GROUP: tl.constexpr,
        ROWS: tl.constexpr,
        OUT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Few rows: one dot product per output column, on the vector units.

        ``ROWS`` is the real row count rounded up to a power of two for
        ``tl.arange``; the tail is masked, so no matrix tile is wasted.
        """
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_out
        rows = tl.arange(0, ROWS)

        # 64-bit per-column bases, as in the dequantizer (see there).
        col_lo = offs_n.to(tl.int64) * (k_cols // 2)
        col_hi = offs_n.to(tl.int64) * (k_cols // 4)
        col_scale = offs_n.to(tl.int64) * (k_cols // GROUP)

        acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, k_cols, BLOCK_K):
            weight = _packed_tile(q_lo_ptr, q_hi_ptr, scale_ptr,
                                  col_lo, col_hi, col_scale, k0, k_cols, mask_n,
                                  GROUP=GROUP, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
            offs_k = k0 + tl.arange(0, BLOCK_K)
            for m in tl.static_range(ROWS):
                x = tl.load(x_ptr + m * k_cols + offs_k,
                            mask=(m < n_rows) & (offs_k < k_cols),
                            other=0.0).to(tl.float32)
                red = tl.sum(weight * x[None, :], axis=1)
                acc += tl.where(rows[:, None] == m, red[None, :], 0.0)

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]
        out_off = out_ptr + rows[:, None] * n_out.to(tl.int64) + offs_n[None, :]
        out_mask = (rows[:, None] < n_rows) & mask_n[None, :]
        if OUT == 1:
            tl.store(out_off, acc.to(tl.bfloat16), mask=out_mask)
        else:
            tl.store(out_off, acc.to(tl.float16), mask=out_mask)

    _gemv = _sixbit_linear_gemv

except Exception as exc:  # noqa: BLE001 - no triton means no kernel
    _import_error = exc


def reference_dequant(q_lo, q_hi, scale, group, dtype):
    """The torch chain the kernel must match, bit for bit.

    This is the trainer's specification, copied here because the gate needs a
    reference and this repository must not import the trainer.
    """
    n, k = q_lo.shape[0], q_lo.shape[1] * 2
    low = torch.stack([q_lo & 15, q_lo >> 4], dim=2).reshape(n, k)
    high = torch.stack([(q_hi >> s) & 3 for s in (0, 2, 4, 6)], dim=2).reshape(n, k)
    codes = (low | (high << 4)).float() - 32
    return (codes * scale.float().repeat_interleave(group, dim=1)).to(dtype)


def reference_linear(x, q_lo, q_hi, scale, bias, group):
    """The dense path a fused linear replaces: dequantize in ``x``'s dtype, then one matmul."""
    weight = reference_dequant(q_lo, q_hi, scale, group, x.dtype)
    return torch.nn.functional.linear(x, weight, bias)


def enabled() -> bool:
    """True if the kernel is there and has not been switched off."""
    global _import_error, _logged
    if _import_error is not None:
        if not _logged:
            _logged = True
            log.info("triton sixbit dequantizer unavailable: %s", _import_error)
        return False
    import os
    return os.environ.get("XPU_KERNELS_NO_SIXBIT", "") in ("", "0")


def _launch(q_lo, q_hi, scale, group, out, dtype):
    """The raw launch -- no gate, no checks; the probe uses this too."""
    n, half = q_lo.shape
    k = half * 2
    blocks = _triton.cdiv(k, TILE)
    _kernel[(n * blocks,)](
        q_lo, q_hi, scale, out,
        k, blocks,
        GROUP=group, OUT=_OUT[dtype], TILE=TILE, num_warps=NUM_WARPS)
    return out


def _launch_linear(x, q_lo, q_hi, scale, bias, group, out):
    """The raw fused-linear launch -- no gate, no checks; the probe uses this too.

    Only the fused reduction is launched here; :func:`linear_sixbit` picks
    between it and the dequantize path by row count.
    """
    n, k = q_lo.shape[0], q_lo.shape[1] * 2
    rows = x.shape[0]
    # ``tl.arange`` needs a power of two; the tail rows are masked.
    rows_pad = 1 << (rows - 1).bit_length()
    # ``bias`` is only read when HAS_BIAS=1; a real tensor stands in otherwise,
    # because a Triton launch does not take None for a pointer.
    _gemv[(_triton.cdiv(n, BLOCK_N),)](
        x, q_lo, q_hi, scale, bias if bias is not None else out, out,
        k, n, rows,
        GROUP=group, ROWS=rows_pad, OUT=_OUT[x.dtype],
        HAS_BIAS=0 if bias is None else 1,
        BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=NUM_WARPS)
    return out


def _check(q_lo, q_hi, scale, group, dtype):
    for name, t in (("q_lo", q_lo), ("q_hi", q_hi)):
        if t.dtype != torch.uint8:
            raise TypeError(f"{name} must be uint8, got {t.dtype}")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if scale.dtype != torch.float16:
        raise TypeError(f"scale must be float16, got {scale.dtype}")
    if not scale.is_contiguous():
        raise ValueError("scale must be contiguous")
    if group not in GROUPS:
        raise ValueError(f"6-bit group {group} is not one of {GROUPS}")
    if dtype not in _OUT:
        raise TypeError(f"cannot dequantize 6-bit to {dtype}")
    if q_lo.dim() != 2:
        raise ValueError(f"q_lo must be 2-D [N, K/2], got {tuple(q_lo.shape)}")
    n, k = q_lo.shape[0], q_lo.shape[1] * 2
    if q_hi.shape != (n, k // 4) or scale.shape != (n, k // group):
        raise ValueError(
            f"shapes disagree: q_lo {tuple(q_lo.shape)}, q_hi {tuple(q_hi.shape)}, "
            f"scale {tuple(scale.shape)} for group {group}")
    devices = {t.device for t in (q_lo, q_hi, scale)}
    if len(devices) != 1:
        raise ValueError(f"the planes are on different devices: {devices}")


def dequant_sixbit(q_lo, q_hi, scale, group, dtype):
    """Rebuild the dense ``[N, K]`` weight from its 6-bit planes.

    ``q_lo`` is uint8 ``[N, K/2]``, ``q_hi`` uint8 ``[N, K/4]``, ``scale``
    float16 ``[N, K/group]``; the result is bit-identical to
    :func:`reference_dequant`.
    """
    _check(q_lo, q_hi, scale, group, dtype)
    _GATE.require()
    n, k = q_lo.shape[0], q_lo.shape[1] * 2
    out = torch.empty(n, k, dtype=dtype, device=q_lo.device)
    return _launch(q_lo, q_hi, scale, group, out, dtype)


def linear_sixbit(x, q_lo, q_hi, scale, bias, group):
    """``x @ W.T + bias`` from the 6-bit planes, for at most :data:`MAX_ROWS` rows.

    For at most :data:`GEMV_ROWS` rows the weight is read fused: each program
    reads the columns it owns once and multiplies them against every row, so a
    decode step moves about a quarter of the dense path's bytes.  Above that
    row count the same entry point runs the dequantize-then-matmul path, which
    measured faster there (the matrix-unit fusion was parity on the big layers
    and about 3x slower on the smallest, 1024x4096).  The row count picks the
    faster path, so enabling this entry point cannot regress its caller.

    ``x`` is bfloat16 or float16 shaped ``[..., K]``; the result is ``[..., N]``
    in that dtype.  The accuracy contract is the dense path's (see
    :data:`REL_LINEAR`): a matmul's reduction order is not fixed, so equality
    is not the criterion.
    """
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"linear_sixbit takes bfloat16 or float16 activations, got {x.dtype}")
    _check(q_lo, q_hi, scale, group, x.dtype)
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if x.device != q_lo.device:
        raise ValueError(f"x is on {x.device}, the weight on {q_lo.device}")
    n, k = q_lo.shape[0], q_lo.shape[1] * 2
    if x.dim() < 1 or x.shape[-1] != k:
        raise ValueError(f"x must end in K={k} columns, got {tuple(x.shape)}")
    rows = x.numel() // k
    if rows > MAX_ROWS:
        raise ValueError(f"linear_sixbit takes at most {MAX_ROWS} rows, got {rows}")
    if bias is not None and (bias.shape != (n,) or bias.dtype != x.dtype
                             or bias.device != x.device):
        raise ValueError(
            f"bias must be {x.dtype} [{n}] on {x.device}, got "
            f"{bias.dtype} {tuple(bias.shape)} on {bias.device}")
    _GATE.require()
    if rows > GEMV_ROWS:
        # Above the fused range the dequantize path measured faster; running it
        # here is what lets this entry point be enabled for every allowed row
        # count without a choice in the caller.
        weight = dequant_sixbit(q_lo, q_hi, scale, group, x.dtype)
        return torch.nn.functional.linear(x, weight, bias)
    _LINEAR.require()
    out = torch.empty(*x.shape[:-1], n, dtype=x.dtype, device=x.device)
    _launch_linear(x.reshape(rows, k), q_lo, q_hi, scale, bias, group,
                   out.reshape(rows, n))
    return out


def usable(q_lo) -> bool:
    """May the six-bit kernels be used for this input?  Never raises.

    The caller asks once for both entry points: a closed fused-linear gate has
    to be a ``False`` here, because the caller's fallback is chosen from this
    answer and ``linear_sixbit`` would otherwise raise instead of falling back.
    """
    try:
        if not enabled():
            return False
        if not isinstance(q_lo, torch.Tensor):
            return False
        if q_lo.dtype != torch.uint8:
            return False
        if q_lo.device.type not in ACCELERATORS:
            return False
        if not q_lo.is_contiguous():
            return False
        return _GATE.ok() and _LINEAR.ok()
    except Exception:  # noqa: BLE001 - the contract is that this never raises
        return False


def _random_planes(device, n, k, group):
    """The planes of a synthetic weight, with the probe's own generator."""
    gen = torch.Generator(device=device).manual_seed(0)
    q_lo = torch.randint(0, 256, (n, k // 2), generator=gen, device=device,
                         dtype=torch.uint8)
    q_hi = torch.randint(0, 256, (n, k // 4), generator=gen, device=device,
                         dtype=torch.uint8)
    scale = (torch.rand(n, k // group, generator=gen, device=device) * 0.02).to(torch.float16)
    return q_lo, q_hi, scale


def _probe(ref):
    """The dequantizer against the chain, on a production-shaped synthetic weight."""
    if _kernel is None:
        raise RuntimeError("the triton sixbit dequantizer is not available here")
    device = probe_device()
    n, k, group = 512, 4096, 32
    q_lo, q_hi, scale = _random_planes(device, n, k, group)
    pairs = {}
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        want = ref(q_lo, q_hi, scale, group, dtype)
        out = torch.empty(n, k, dtype=dtype, device=device)
        pairs[f"sixbit {dtype}"] = (_launch(q_lo, q_hi, scale, group, out, dtype), want)
    return pairs


def _probe_linear(ref):
    """The fused linear against the dense path it replaces, both dtypes and bias."""
    if _gemv is None:
        raise RuntimeError("the triton sixbit linear is not available here")
    device = probe_device()
    n, k, group, rows = 512, 4096, 32, 3
    q_lo, q_hi, scale = _random_planes(device, n, k, group)
    pairs = {}
    for dtype in (torch.bfloat16, torch.float16):
        gen = torch.Generator(device=device).manual_seed(1)
        x = torch.randn(rows, k, generator=gen, device=device).to(dtype)
        bias = torch.randn(n, generator=gen, device=device).to(dtype)
        for b, tag in ((None, "no bias"), (bias, "bias")):
            out = torch.empty(rows, n, dtype=dtype, device=device)
            _launch_linear(x, q_lo, q_hi, scale, b, group, out)
            pairs[f"linear {dtype} {tag}"] = (out, ref(x, q_lo, q_hi, scale, b, group))
    return pairs


def _default_reference():
    return reference_dequant


def _default_linear_reference():
    # Derived, not fixed: a caller that injects its dequantizer must be compared
    # against its own dense path, not against this module's copy.
    base = _GATE.reference or reference_dequant
    return lambda x, q_lo, q_hi, scale, bias, group: torch.nn.functional.linear(
        x, base(q_lo, q_hi, scale, group, x.dtype), bias)


_GATE = Gate(
    "sixbit_dequant", _probe,
    default_reference=_default_reference,
    env="XPU_KERNELS_NO_SIXBIT",
    num_warps=NUM_WARPS,
)

_LINEAR = Gate(
    "sixbit_linear", _probe_linear,
    default_reference=_default_linear_reference,
    env="XPU_KERNELS_NO_SIXBIT",
    num_warps=NUM_WARPS,
    rel=REL_LINEAR,
)


def set_reference(fn=None):
    """Set (or clear) the dequantizer's reference; the fused linear follows it."""
    _GATE.set_reference(fn)
    _LINEAR.set_reference(None)  # re-arm: its reference is derived from _GATE's


def gates():
    """The gates of this module, by name."""
    return {"sixbit_dequant": _GATE, "sixbit_linear": _LINEAR}
