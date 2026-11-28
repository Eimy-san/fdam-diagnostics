"""Fixed separable 2D Haar transform and the legacy row-difference control.

Both operate independently on each channel of each nonoverlapping 2x2 block.
An unmatched bottom row or rightmost column is truncated, so odd spatial
sizes shrink. The row-difference front end is a legacy ablation: it
concatenates a low-pass band, the same row-difference band twice, and a zero
band. It is neither the Haar transform nor an invertible change of basis.
"""

from __future__ import annotations

import torch


def _evenize(x):
    return x[..., : x.shape[-2] // 2 * 2, : x.shape[-1] // 2 * 2]


def haar_decompose(x):
    """Return [LL, LH, HL, HH] with orthonormal 2x2 blocks.

    The output has 4C channels at floor(H/2) x floor(W/2). Odd trailing rows
    or columns are dropped, matching the historical implementation.
    """
    x = _evenize(x)
    a, b, c, d = (
        x[..., 0::2, 0::2],
        x[..., 0::2, 1::2],
        x[..., 1::2, 0::2],
        x[..., 1::2, 1::2],
    )
    ll = 0.5 * (a + b + c + d)
    lh = 0.5 * (a + b - c - d)  # row difference
    hl = 0.5 * (a - b + c - d)  # column difference
    hh = 0.5 * (a - b - c + d)
    return torch.cat((ll, lh, hl, hh), dim=1)


def row_diff_decompose(x):
    """Legacy RowDiff front end: [low-pass, row diff, row diff, zero].

    Kept only so the historical ablation can be reproduced for inspection.
    """
    x = _evenize(x)
    a, b, c, d = (
        x[..., 0::2, 0::2],
        x[..., 0::2, 1::2],
        x[..., 1::2, 0::2],
        x[..., 1::2, 1::2],
    )
    low = 0.5 * (a + b + c + d)
    row = 0.5 * (a + b - c - d)
    zero = torch.zeros_like(low)
    return torch.cat((low, row, row, zero), dim=1)
