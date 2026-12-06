"""The exact torch chain the fused 6-bit kernel must reproduce, bit for bit.

Copied from the trainer's specification (``B580-diffusion-training``,
``docs/tasks/sixbit-kernels.md`` section 2).  The kernels repository must not
import the trainer, so the tests carry their own copy; the kernel module
carries a second copy for its self-test probe.
"""

import torch


def reference_dequant(q_lo, q_hi, scale, group, dtype):
    n, k = q_lo.shape[0], q_lo.shape[1] * 2
    low = torch.stack([q_lo & 15, q_lo >> 4], dim=2).reshape(n, k)
    high = torch.stack([(q_hi >> s) & 3 for s in (0, 2, 4, 6)], dim=2).reshape(n, k)
    codes = (low | (high << 4)).float() - 32
    return (codes * scale.float().repeat_interleave(group, dim=1)).to(dtype)
