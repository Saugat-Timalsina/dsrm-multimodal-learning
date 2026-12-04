# Inspecting the frozen study

A *freeze* records the files used at a particular stage and their checksums. In this study, the first feature tables (V1) were revised before modelling. Phase 6 used the final tables (V2) for Experiments 2 and 3 (E2 and E3). See the [study history](../eeg_ecg_study/protocols/) and the separate [framework version history](../dsrm_framework/).

Use a fresh checkout. All commands below start at the repository root in a POSIX shell. The first group requires only Python 3.11+ and reads saved records. The release checks ran with Python 3.12.16.

```sh
python3 -B reproducibility/verification/verify.py
(cd dsrm_framework && python3 -B -m unittest discover -s tests -v)
(cd dsrm_framework && python3 -B -m examples.demo)
```

Expect E2 and E3 summaries, zero Holm rejections in each, and a synthetic vector in requested order. The verifier checks file sizes and SHA-256 against [the manifest](../RELEASE_MANIFEST.csv), checks distributed results against freeze hashes, compares primary performance and contrast tables with the earlier metric and inference records (6G and 6H), and recomputes mean differences and Holm adjustments. The manifest omits itself to avoid recursion. Git identifies the complete tree. A matching local manifest alone cannot authenticate authorship.

With authorized access to the original tree, also run

```sh
python3 -B reproducibility/verification/verify.py --source /path/to/DSRM
```

This additional check uses the [source controls](manifests/source_controls.csv), exact frozen feature headers, cohort and trial keys, recorded folds, predictions and saved participant metrics. It requires both historical and final files. It prints aggregate counts only. A fresh dataset download cannot supply these historical predictions.

## Historical environments

The V1 record and Phase 6 environment record identify Python 3.11.5 on Windows. The two recovered dependency lists are separate. Neither proves the V2 invocation. For code inspection or an independently authorized reconstruction, create isolated environments outside the checkout. Package availability and installation have not been tested here.

```sh
work=$(mktemp -d)
python3.11 -m venv "$work/p5"
"$work/p5/bin/python" -m pip install -r reproducibility/environment/phase5.txt
python3.11 -m venv "$work/p6"
"$work/p6/bin/python" -m pip install -r reproducibility/environment/phase6.txt
```

Windows uses `Scripts/python.exe`. Review [source edits](../SOURCE_TO_RELEASE_MAP.csv) before running historical code. The release replaces hard-coded workstation roots in selected executable files and the general config. Work from a disposable copy of `bbbd_phase5` with sibling `data`. Some diagnostics retain Windows path conventions, downloads or archive assumptions. Recorded absolute paths in historical manifests are evidence strings. Resolve filenames against the source map. Never run historical writers inside a freeze or the release checkout.

## From saved predictions to Tables A–C

This optional recipe documents the original reporting interfaces. **Untested in this release.** It computes new bootstrap and signed-rank outputs in a fresh scratch location. It needs separately authorized prediction files, the matching freeze and the Phase 6 environment above. It performs no fitting. Compare values, since timestamps, platform details, floating-point behavior and plot metadata may change hashes.

```sh
set -eu
src=/path/to/authorized/DSRM/Phase6_ML
s=eeg_ecg_study/Phase6_ML/scripts
o=$(mktemp -d)
py="$work/p6/bin/python"
"$py" "$s/phase6g_metrics.py" \
  --svm-pred "$src/outputs/6D_svm/phase6d_svm_outer_predictions.csv" \
  --rf-pred "$src/outputs/6E_random_forest/phase6e_rf_outer_predictions.csv" \
  --knn-pred "$src/outputs/6F_knn/phase6f_knn_outer_predictions.csv" --outdir "$o/g"
"$py" "$s/phase6h_modality_inference.py" \
  --participant-metrics "$o/g/phase6g_participant_metrics.csv" --outdir "$o/h"
"$py" "$s/phase6i_primary_reporting.py" \
  --freeze-manifest "$src/inputs/frozen/phase5_v2_final_scientific_freeze.json" \
  --performance-summary "$o/g/phase6g_performance_summary.csv" \
  --modality-contrasts "$o/h/phase6h_modality_contrasts.csv" \
  --phase6g-manifest "$o/g/phase6g_run_manifest.json" \
  --phase6h-manifest "$o/h/phase6h_run_manifest.json" --outdir "$o/i"
```

6I creates the primary plots. The separate [6K plotting helpers](../eeg_ecg_study/Phase6_ML/scripts/phase6k_figures.py) take the distributed presentation digests as pandas frames and new PNG/PDF paths. The original poster assembly driver is excluded.

## Where reproduction stops

Training requires the exact V2 tables and manifest. Scripts 6A–6C inspect inputs and splits, 6D–6F fit models, and 6J handles separate pooled work. Extraction requires [source products](../docs/data_availability.md), cohort decisions, V1 archived rows and intermediate records. Stages 10–12 build and freeze V1. Preserve the original V1 archive layout before stages 13–16. Some freeze checks require original byte identities even for configuration files. Do not substitute a newly generated manifest or relax those checks. No extraction, training, pooled replay, plot regeneration or historical environment installation was attempted. See [limits](known_limitations.md) and [QA](QA.md).
