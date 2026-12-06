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

__all__ = ["dequant_sixbit", "enabled", "gates", "reference_dequant",
           "set_reference", "usable"]

#: Group sizes the format is built for: a scale per this many columns.
GROUPS = (32, 64, 128)

#: Columns per program.  A multiple of every group size and of 4, so a tile
#: never straddles a scale change or splits a packed byte's neighbourhood.
TILE = 1024

NUM_WARPS = 4

#: Output dtype as a compile-time branch: fp32, bf16, fp16.
_OUT = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}

_kernel = None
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


def enabled() -> bool:
    """True if the kernel is there and has not been switched off."""
    if _kernel is not None:
        return True
    global _import_error, _logged
    if _import_error is not None:
        if not _logged:
            _logged = True
            log.info("triton sixbit dequantizer unavailable: %s", _import_error)
        return False
    import os
    if os.environ.get("XPU_KERNELS_NO_SIXBIT", "") not in ("", "0"):
        return False
    return True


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


def usable(q_lo) -> bool:
    """May the fused dequantizer be used for this input?  Never raises."""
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
        return _GATE.ok()
    except Exception:  # noqa: BLE001 - the contract is that this never raises
        return False


def _probe(ref):
    """The kernel against the chain, on a production-shaped synthetic weight."""
    if _kernel is None:
        raise RuntimeError("the triton sixbit dequantizer is not available here")
    device = probe_device()
    gen = torch.Generator(device=device).manual_seed(0)
    n, k, group = 512, 4096, 32
    q_lo = torch.randint(0, 256, (n, k // 2), generator=gen, device=device,
                         dtype=torch.uint8)
    q_hi = torch.randint(0, 256, (n, k // 4), generator=gen, device=device,
                         dtype=torch.uint8)
    scale = (torch.rand(n, k // group, generator=gen, device=device) * 0.02).to(torch.float16)
    pairs = {}
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        want = ref(q_lo, q_hi, scale, group, dtype)
        out = torch.empty(n, k, dtype=dtype, device=device)
        pairs[f"sixbit {dtype}"] = (_launch(q_lo, q_hi, scale, group, out, dtype), want)
    return pairs


def _default_reference():
    return reference_dequant


_GATE = Gate(
    "sixbit_dequant", _probe,
    default_reference=_default_reference,
    env="XPU_KERNELS_NO_SIXBIT",
    num_warps=NUM_WARPS,
)


def set_reference(fn=None):
    """Set (or clear) the reference the gate compares against."""
    _GATE.set_reference(fn)


def gates():
    """The gates of this module, by name."""
    return {"sixbit_dequant": _GATE}
