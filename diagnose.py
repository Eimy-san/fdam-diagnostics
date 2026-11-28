#!/usr/bin/env python3
"""Command-line checks for the FDAM module without research inputs.

Every run builds a fresh model with fixed seeds, so no checkpoint is loaded and
no dataset is touched. The optional YOLO11n check requires the Ultralytics
package and uses a synthetic six-class detector built from the installed
package's architecture YAML; it never downloads weights or reads images.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

from models.fdam import FDAM
from models.presets import available_presets, build_preset


def _summary(name, model, channels=64):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    gate_like = sum(
        p.numel()
        for name_, p in model.named_parameters()
        if name_.split(".")[-1] in {"alpha", "beta", "gamma"}
    )
    print(
        f"{name}: {type(model).__name__} parameters={total:,} "
        f"trainable={trainable:,} gate_tensors={gate_like}"
    )
    return total, gate_like


def _forward_check(name, model, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 64, 40, 40, generator=generator)
    model.eval()
    with torch.no_grad():
        y = model(x)
    assert y.shape == x.shape, f"{name}: output shape {tuple(y.shape)} != input"
    assert torch.isfinite(y).all(), f"{name}: non-finite output"
    print(f"{name}: forward ok, output finite, shape {tuple(y.shape)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        default="sigmoid",
        choices=sorted(available_presets()),
        help="FDAM preset to build (default: sigmoid)",
    )
    parser.add_argument(
        "--gamma-mode",
        default=None,
        choices=("sigmoid", "rezero"),
        help="override the outer-gate parameterization",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="override the nominal residual scale s",
    )
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--yolo",
        action="store_true",
        help="also run the optional random-weight YOLO11n forward check",
    )
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    name = args.variant
    if args.gamma_mode is not None or args.scale is not None:
        name = f"{args.variant}(custom)"
    model = build_preset(
        args.variant,
        channels=args.channels,
        gamma_mode=args.gamma_mode,
        residual_scale=args.scale,
    )
    _summary(name, model, args.channels)
    _forward_check(name, model, args.seed)

    if args.yolo:
        from yolo_check import yolo11n_forward_check

        yolo11n_forward_check(args.variant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
