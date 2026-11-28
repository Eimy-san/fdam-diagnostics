# FDAM diagnostics

**Local code-only candidate.** It contains the Frequency-Decomposed Adaptive Fusion Module (FDAM), an optional YOLO11n integration check, and offline analysis code. It does not contain a model trained on steel defects, an experiment runner, or a results archive.

## Run without research inputs

From this directory, use an environment with the dependencies already installed (or install from separately supplied compatible wheels). `requirements-model.txt` is for the standalone PyTorch checks; `requirements-yolo.txt` adds the optional detector path. The pins describe the locally tested CPU setup, not the historical training environment. It was checked with Python 3.9.6. The commands below do not fetch packages, weights, or datasets.

```sh
python -B diagnose.py
python -B diagnose.py --gamma-mode rezero
python -B diagnose.py --variant dose --scale 0.20
python -B -m unittest discover -s tests -v
```

With the optional dependencies installed, run the synthetic image forward check:

```sh
YOLO_CONFIG_DIR="$(mktemp -d)" python -B diagnose.py --yolo
```

This builds a randomly initialized six-class YOLO11n from the installed package's architecture YAML, wraps its three Detect inputs, and checks parameter registration and finite output. It does not measure accuracy or load a checkpoint. The optional check disables Ultralytics online mode and automatic installs; it can create local settings in `YOLO_CONFIG_DIR`. The adapter uses internal Detect fields; only the pinned adapter path on CPU was checked, not YOLO training, validation on images, export, acceleration, or other versions/heads.

### Variant semantics

- The `sigmoid` preset has input-independent, per-channel branch gates, a sigmoid outer gate, and nominal `s=0.10`. With zero-initialized logits, the starting multiplier is `0.025` per branch. Raw ReZero gamma instead gives exact identity at initialization. The preserved fallback for a module missing `gamma_mode` is raw gamma; this is not verification of any historical artifact or support for loading checkpoints.
- `freqonly` keeps the frequency and gamma gates. `dose` disables the spatial branch and all gates. `static` keeps both branches with neither gate and `s=0.025`. `input_dependent` uses input-conditioned branch gates and no gamma. Disabling a gate omits its multiplication; `s` is a coefficient, not measured residual energy.
- `pixel_unshuffle` replaces Haar with the permutation control (`pixelshuffle` in the API). `row_diff` is available via the FDAM API as a legacy control; one detail band is duplicated and another zeroed. The direct FDAM constructor defaults to `residual_scale=1.0`, unlike the `sigmoid` diagnostic preset.

## Regenerate analysis from authorized archived results

This path recalculates summaries, CSVs, TeX table rows, and figures from **recorded results**, not from images, an inference run, or a new training run. `repro/requirements.txt` lists the direct analysis dependencies; this path does not require PyTorch or Ultralytics. No archive, manifest, generated tables, or figures are shipped.

```sh
python -B repro/freeze_inputs.py --list-sources
python -B repro/reproduce.py --inputs-dir path/to/authorized-snapshot \
  --generated-dir outputs/tables --figures-dir outputs/figures
```

The input directory must contain `selected_results.json` and `source_manifest.json` matching the exact v1 contract in `repro/sources.py`. Use new or empty output directories. To prepare a snapshot from a complete, authorized set of original result JSONs, use `python -B repro/freeze_inputs.py --results-dir path/to/results --output-dir path/to/new-snapshot`. Add `--check` to verify an existing snapshot against those originals without writing. The generator checks the snapshot and selected-leaf hashes/schema; that does not establish which executable, split, or checkpoint produced a score.

AP values are recorded test scores; per-class entries refer to AP50:95, not AP50. Run-level SD is across seeds, not over test images. Channel-level gate dispersion and pooled sample-by-channel dispersion are not comparable or evidence of learned adaptation on their own. Contrast intervals are exploratory; paired intervals additionally require genuinely comparable runs, not just matching seed labels. A single comparator run does not support interval estimation. Dose-level fits are descriptive, and there is no multiplicity adjustment.

## Dataset, checkpoint, and runner replay are unavailable

The NEU-DET and GC10-DET YAML files are layout and class-order templates, **not split manifests**. Set the dataset root locally if using them separately. The original dataset bytes, converted labels, exact split membership, pretrained initialization, trained weights, hardware/software environment, and run-to-artifact identities are not supplied or validated here. The old training and evaluation runners are intentionally not shipped: they depended on project-local or remote assets, device assumptions, and in several cases embedded historical reference scores or relied on historical defaults. Repeating a seed or using these presets does not recreate an author run.

## Provenance and sharing review

- `models/frequency_decomp.py` is retained from the local implementation. `models/fdam.py` retains the branch calculations and legacy gamma fallback, and adapts the Detect injection, input validation, and documentation for this candidate. The symbol paths are retained for clarity, not as a promise of checkpoint compatibility. `models/presets.py` transcribes architecture settings from `experiments/exp_resigma.py`, `experiments/exp_freq_multiseed.py`, and the input-dependent runner family. The diagnostic CLI and tests are new.
- `repro/` comes from the existing offline core analysis: extraction, statistical routines, plots, and source selection are retained; the entry points require explicit input/output locations or list sources without data. The original test with fixed reported values is not included.
- No project-wide license or grant to redistribute was identified. This candidate does not assign a license. No dependency, upstream model YAML, third-party attention implementation, journal template, dataset, weight, or numerical archive is vendored. The local GC10-DET notice names CC BY 4.0; it is not a license for this code, NEU-DET, or the project archives. Dataset and archive rights require a separate review.
- Local dependency notices identify PyTorch as BSD-3-Clause, torchvision as BSD, NumPy and SciPy as BSD-style, and Matplotlib under its own license agreement. The installed Ultralytics package carries AGPL-3.0. The adapter imports and relies on Ultralytics internals; confirm the applicable obligations or a separately granted license before distributing it or granting outside access. Not vendoring Ultralytics does not resolve that review.

Keep this repository private until ownership, licensing, coauthor approval, and any reviewer-access plan are confirmed; private visibility does not itself authorize sharing or resolve dependency obligations.
