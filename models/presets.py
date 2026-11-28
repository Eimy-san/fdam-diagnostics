"""Named FDAM presets matching the recorded experiment configurations.

The presets transcribe architecture settings from the historical runner
scripts (exp_resigma, exp_freq_multiseed, and the input-dependent family).
They describe the module configuration, not verified checkpoint provenance.
"""

from __future__ import annotations

from models.fdam import FDAM


PRESETS = {
    "sigmoid": dict(
        use_freq=True,
        use_spatial=True,
        use_gates=True,
        use_gamma=True,
        gamma_mode="sigmoid",
        residual_scale=0.10,
    ),
    "freqonly": dict(
        use_freq=True,
        use_spatial=False,
        use_gates=True,
        use_gamma=True,
        gamma_mode="sigmoid",
        residual_scale=0.10,
    ),
    "dose": dict(
        use_freq=True,
        use_spatial=False,
        use_gates=False,
        use_gamma=False,
        residual_scale=0.10,
    ),
    "static": dict(
        use_freq=True,
        use_spatial=True,
        use_gates=False,
        use_gamma=False,
        residual_scale=0.025,
    ),
    "input_dependent": None,  # handled by build_preset
    "pixel_unshuffle": dict(
        use_freq=True,
        use_spatial=True,
        use_gates=True,
        use_gamma=True,
        gamma_mode="sigmoid",
        residual_scale=0.10,
        decomposition="pixelshuffle",
    ),
}


def available_presets():
    return set(PRESETS) | {"row_diff"}


def build_preset(name, channels, *, gamma_mode=None, residual_scale=None, **extra):
    """Build a preset FDAM; explicit arguments override preset values."""
    if name == "input_dependent":
        raise ValueError(
            "input_dependent requires the SE-style MLP variant, which is not "
            "included in this code-only release"
        )
    if name == "row_diff":
        kwargs = dict(PRESETS["sigmoid"])
        kwargs["decomposition"] = "row_diff"
    else:
        kwargs = dict(PRESETS[name])
    if gamma_mode is not None:
        kwargs["gamma_mode"] = gamma_mode
    if residual_scale is not None:
        kwargs["residual_scale"] = float(residual_scale)
    kwargs.update(extra)
    return FDAM(channels, **kwargs)
