# FDAM diagnostics

Companion code for the paper *"Can Learnable Gates Learn? A Diagnostic Study of Gated Frequency–Spatial Fusion in Lightweight Object Detectors."*

The repository contains the Frequency-Decomposed Adaptive Fusion Module (FDAM), a YOLO11n integration check, and the offline analysis code, together with the frozen per-run results used in the paper. It does not contain the original images, converted labels, or trained checkpoints.

## Contents

- `models/` — FDAM module, Haar decomposition, and architecture presets.
- `diagnose.py`, `tests/` — standalone CPU checks of the module variants.
- `repro/` — analysis scripts plus `repro/inputs/`, which holds the frozen per-run evaluation results (`selected_results.json`) and their source manifest (`source_manifest.json`).

## Module checks

```sh
python -B diagnose.py
python -B diagnose.py --gamma-mode rezero
python -B diagnose.py --variant dose --scale 0.20
python -B -m unittest discover -s tests -v
```

With PyTorch and the optional YOLO dependencies installed, the synthetic forward check is:

```sh
YOLO_CONFIG_DIR="$(mktemp -d)" python -B diagnose.py --yolo
```

### Variant semantics

- `sigmoid`: input-independent per-channel branch gates and a sigmoid outer gate; nominal `s=0.10`, giving `0.025` per branch at initialization.
- `freqonly`: frequency branch with gates; `dose`: ungated frequency-only; `static`: both branches with fixed `s=0.025` and no gates; `input_dependent`: input-conditioned branch gates without an outer gate.
- `pixel_unshuffle` is the space-to-depth control; `row_diff` is a legacy front-end control.

## Reproduce the paper's tables and figures

The analysis uses only the frozen per-run scores; it requires no PyTorch, Ultralytics, datasets, or weights.

```sh
pip install -r repro/requirements.txt
python -B repro/reproduce.py --inputs-dir repro/inputs --generated-dir outputs/tables --figures-dir outputs/figures
```

`repro/smoke_test.py` runs the same pipeline against fixed expected values. To rebuild the frozen inputs from a complete set of original result JSONs, use `repro/freeze_inputs.py`.

AP values are recorded test scores; per-class entries refer to AP50:95, not AP50. Run-level SD is across seeds, not over test images. Contrast intervals are computed from three runs per configuration; no equivalence margin was set.

## Datasets

The NEU-DET YAML files are layout and class-order templates; set the dataset root locally. NEU-DET is available from its authors, and GC10-DET from its official repository (see the paper's Data availability statement). The original dataset bytes, converted labels, and trained checkpoints are not redistributed here.

## License notes

No project-wide license is assigned yet. Third-party notices: PyTorch, torchvision, NumPy, and SciPy are BSD-style; Matplotlib has its own license. The YOLO adapter relies on the Ultralytics package (AGPL-3.0); confirm the applicable obligations before redistributing it.
