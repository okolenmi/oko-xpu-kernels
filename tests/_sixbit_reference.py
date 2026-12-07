"""The exact torch chain the fused 6-bit kernel must reproduce, bit for bit.

Copied from the trainer's specification (``B580-diffusion-training``,
``archive/sixbit-kernels-done.md`` section 2).  The kernels repository must not
import the trainer, so the tests carry their own copy; the kernel module
carries a second copy for its self-test probe.

``random_planes`` is the shared input builder: random codes with all 64 values
planted in row 0, and scales that include 0 and subnormal fp16 values.
"""

import torch


def reference_dequant(q_lo, q_hi, scale, group, dtype):
    n, k = q_lo.shape[0], q_lo.shape[1] * 2
    low = torch.stack([q_lo & 15, q_lo >> 4], dim=2).reshape(n, k)
    high = torch.stack([(q_hi >> s) & 3 for s in (0, 2, 4, 6)], dim=2).reshape(n, k)
    codes = (low | (high << 4)).float() - 32
    return (codes * scale.float().repeat_interleave(group, dim=1)).to(dtype)


def _plant_all_codes(q_lo, q_hi):
    """Put codes 0..63 into row 0, so every comparison sees the whole range."""
    codes = torch.arange(64, device=q_lo.device, dtype=torch.uint8)
    q_lo[0, :32] = (codes[0::2] & 15) | ((codes[1::2] & 15) << 4)
    quads = codes.reshape(16, 4)
    q_hi[0, :16] = (quads[:, 0] | (quads[:, 1] << 2)
                    | (quads[:, 2] << 4) | (quads[:, 3] << 6))


def random_planes(n, k, group, seed=0, device="xpu"):
    """``(q_lo, q_hi, scale)`` for a random ``[n, k]`` weight of the 6-bit format."""
    gen = torch.Generator(device=device).manual_seed(seed)
    q_lo = torch.randint(0, 256, (n, k // 2), generator=gen, device=device,
                         dtype=torch.uint8)
    q_hi = torch.randint(0, 256, (n, k // 4), generator=gen, device=device,
                         dtype=torch.uint8)
    _plant_all_codes(q_lo, q_hi)
    scale = (torch.rand(n, k // group, generator=gen, device=device) * 0.02).to(torch.float16)
    flat = scale.view(-1)
    flat[::4093] = 0.0                                   # a zero group is legal
    flat[7::4093] = torch.tensor(5.960464477539063e-08, dtype=torch.float16)
    return q_lo, q_hi, scale
