"""Frequency-Decomposed Adaptive Fusion Module (FDAM).

The module wraps a YOLO detection head by transforming each neck feature map
in place. Each level owns its parameters; the module never mixes information
across scales. The branch computations follow the submitted manuscript, and
the gate flags mirror the historical implementation: disabling a gate omits
its multiplication rather than substituting a fixed 0.5.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from models.frequency_decomp import haar_decompose, row_diff_decompose


class FrequencyBranch(nn.Module):
    """Haar or space-to-depth front end followed by projection and SE."""

    def __init__(self, channels, bottleneck=16, decomposition="haar"):
        super().__init__()
        if decomposition not in {"haar", "pixelshuffle", "row_diff"}:
            raise ValueError(f"unsupported decomposition: {decomposition!r}")
        self.decomposition = decomposition
        hidden = bottleneck
        se_hidden = max(hidden // 2, 4)
        self.project_in = nn.Conv2d(4 * channels, hidden, 1, bias=False)
        self.norm = nn.BatchNorm2d(hidden)
        self.act = nn.SiLU()
        self.project_out = nn.Conv2d(hidden, channels, 1, bias=True)
        self.se_reduce = nn.Conv2d(channels, se_hidden, 1, bias=True)
        self.se_expand = nn.Conv2d(se_hidden, channels, 1, bias=True)

    def forward(self, x):
        if self.decomposition == "haar":
            z = haar_decompose(x)
        elif self.decomposition == "row_diff":
            z = row_diff_decompose(x)
        else:
            z = self._pixel_unshuffle(x)
        if z.shape[-2:] != x.shape[-2:]:
            z = torch.nn.functional.interpolate(
                z, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        z = self.act(self.norm(self.project_in(z)))
        z = self.project_out(z)
        w = torch.sigmoid(self.se_expand(torch.relu(self.se_reduce(z.mean((2, 3), keepdim=True)))))
        return z * w

    @staticmethod
    def _pixel_unshuffle(x):
        # PixelUnshuffle with downscale factor 2, matching the historical
        # "pixelshuffle" API name (space to depth, not depth to space).
        return torch.nn.functional.pixel_unshuffle(x, 2)


class SpatialBranch(nn.Module):
    """Depthwise 3x3 spatial branch that preserves resolution."""

    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels, bias=False
        )
        self.norm = nn.BatchNorm2d(channels)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.norm(self.depthwise(x)))


class FDAM(nn.Module):
    """Residual two-branch fusion applied to one detector feature level.

    Parameters
    ----------
    channels:
        Feature channels at this level.
    use_freq, use_spatial:
        Whether each branch is computed. At least one must be enabled.
    use_gates:
        Whether per-channel branch gates (alpha, beta) are allocated. With the
        gates enabled, both tensors are allocated even if one branch is
        disabled; only the gate of an enabled branch is applied.
    use_gamma:
        Whether the shared outer gate (gamma) is allocated.
    gamma_mode:
        "sigmoid" wraps gamma in a sigmoid; "rezero" uses the raw, zero-
        initialized value (Bachlechner et al., 2021 style). The fallback for a
        missing mode is "rezero", matching the preserved historical behavior;
        it is not evidence about any specific checkpoint.
    residual_scale:
        Fixed scale ``s`` in the fusion equations. It is a coefficient, not a
        measured residual norm.
    decomposition:
        "haar" (default), "pixelshuffle" (space-to-depth control), or the
        legacy "row_diff" ablation.
    """

    def __init__(
        self,
        channels,
        *,
        use_freq=True,
        use_spatial=True,
        use_gates=True,
        use_gamma=True,
        gamma_mode=None,
        residual_scale=1.0,
        bottleneck=16,
        decomposition="haar",
    ):
        super().__init__()
        if not use_freq and not use_spatial:
            raise ValueError("at least one branch must be enabled")
        self.use_freq = use_freq
        self.use_spatial = use_spatial
        self.use_gates = use_gates
        self.use_gamma = use_gamma
        self.gamma_mode = gamma_mode or "rezero"
        if self.gamma_mode not in {"sigmoid", "rezero"}:
            raise ValueError(f"unsupported gamma_mode: {self.gamma_mode!r}")
        self.residual_scale = float(residual_scale)
        if self.residual_scale <= 0:
            raise ValueError("residual_scale must be positive")

        self.freq_branch = (
            FrequencyBranch(channels, bottleneck, decomposition) if use_freq else None
        )
        self.spatial_branch = SpatialBranch(channels) if use_spatial else None

        if self.use_gates:
            self.alpha = nn.Parameter(torch.zeros(1, channels, 1, 1))
            self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        else:
            self.register_parameter("alpha", None)
            self.register_parameter("beta", None)
        if self.use_gamma:
            self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        else:
            self.register_parameter("gamma", None)

    def _outer(self):
        if not self.use_gamma:
            return None
        return self.gamma if self.gamma_mode == "rezero" else torch.sigmoid(self.gamma)

    @staticmethod
    def _branch_weight(logit):
        if logit is None:
            return None
        return torch.sigmoid(logit)

    def forward(self, x):
        residual = x.new_zeros(x.shape)
        if self.use_freq:
            a_freq = self.freq_branch(x)
            if self.use_gates:
                a_freq = a_freq * torch.sigmoid(self.alpha)
            residual = residual + a_freq
        if self.use_spatial:
            a_spatial = self.spatial_branch(x)
            if self.use_gates:
                a_spatial = a_spatial * torch.sigmoid(self.beta)
            residual = residual + a_spatial
        outer = self._outer()
        if outer is not None:
            residual = residual * outer
        return x + self.residual_scale * residual

    def nominal_initial_multiplier(self):
        """Per-branch coefficient at initialization under zero logits.

        Sigmoid gating gives s/4; raw gamma gives 0 (identity block). The
        nominal value refers to the coefficient, not the realized residual.
        """
        if not self.use_gamma:
            return self.residual_scale
        if self.gamma_mode == "rezero":
            return 0.0
        return self.residual_scale * 0.25
