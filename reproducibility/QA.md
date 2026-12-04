# Release QA · December 3, 2026

Of the 131 files in this repository, 93 match the originals byte for byte. I adapted nine files and added 29 for this version. The [release manifest](../RELEASE_MANIFEST.csv) covers every file except itself. The [source map](../SOURCE_TO_RELEASE_MAP.csv) records original and release identities and grouped exclusions. I keep the complete inventory outside GitHub because some filenames contain private information.

| Category | Files |
|---|---:|
| Configuration | 11 |
| Documentation | 19 |
| Environment | 3 |
| Figure | 18 |
| Frozen result table | 13 |
| Provenance and QC | 18 |
| Repository metadata | 3 |
| Source | 45 |
| Test | 1 |

The count of 18 provenance and quality control (QC) files includes the release manifest itself. Figures comprise nine plots in two formats. The test module contains 11 release tests. Frozen table counts include secondary and presentation tables. QC and freeze manifests are counted separately. Of 35,289 original regular files, 35,187 were omitted. Twelve symbolic links were also excluded. Two read-only inventories agreed on paths, sizes, modification times and SHA-256 of all regular files.

## Original release checks

Ten release check groups passed, zero failed in the final run. These groups cover packaging and saved evidence. See [scientific limits](known_limitations.md) for untested pathways.

| Group | Evidence |
|---|---|
| Source preservation | Two matching inventories. No edits to the authoritative tree. |
| Historical controls | All 26 Phase 5 path comparisons matched. V2 downstream copies agree. |
| Predictions and folds | Complete keys, recorded outer holdouts and inner pair coverage. Participant scores reconcile. |
| Reporting | All primary performance and contrast rows match upstream summaries. Mean differences and Holm decisions reconcile. |
| Figures | All distributed PNG and PDF files matched freeze hashes, decoded or rendered and were visually inspected. |
| Framework | 11 tests and synthetic example pass. Read-only archive adapter preserved tokens for 1,392 restricted bundles. Original assessment suite excluded. |
| Code and metadata | Python compilation, runtime imports for the framework, JSON parsing and citation YAML parsing. Scientific imports checked statically because historical packages were not installed. |
| Navigation | Local Markdown targets resolve. Historical paths and omitted source dependencies are documented. |
| Privacy and size | Reviewed staged paths, textual patterns, pseudonymous study codes, plot metadata and sizes. No detected credential or protected assessment payload. No general redistribution license. |
| Git and integrity | Independent main, sole DSRM origin, empty private upstream at intake. Staged bytes checked against source mapping and release hashes. |

The original Windows account label in frozen provenance is a generic workstation path. Only public study codes needed for method provenance remain. These codes need another privacy review before public release. Automated scans cannot prove absence of sensitive information. File counts and checksums cannot establish scientific validity.


## Checking the reported numbers

I checked the [faculty summary](../docs/PROFESSOR_VEKSLER_HANDOFF.md) against the original performance and comparison tables. All 24 scores in the earlier summary agreed after rounding. The revised table includes macro-F1 for EEG alone and cardiac features alone as well, so all 36 means can be compared directly.

| Primary quantity | Experiment 2 | Experiment 3 | How to read it |
|---|---:|---:|---|
| Participants retained | 25 | 18 | Counted within each experiment |
| Trials in the first extraction (V1) | 250 | 216 | Before the paired exclusion |
| Trials used for modelling (V2) | 250 | 214 | One central window per trial |
| Held-out predictions | 2,250 | 1,926 | Nine per trial, from three classifiers and three feature sets |
| Participant score pairs | 225 | 162 | Balanced accuracy and macro-F1 for each participant, classifier and feature set |
| Recorded inner folds | 600 | 306 | Each possible outer test participant paired with each remaining validation participant |
| Participant differences | 300 | 216 | Twelve planned comparisons per participant |
| Smallest Holm-adjusted p | 0.430 | 1.000 | Rounded to three decimals |
| Comparisons passing Holm at 0.05 | 0 of 12 | 0 of 12 | Separate correction within each experiment |

[Experiment 2 scores](../eeg_ecg_study/results/primary/phase6i_table_B_exp2_performance.csv) · [Experiment 3 scores](../eeg_ecg_study/results/primary/phase6i_table_B_exp3_performance.csv) · [Experiment 2 comparisons](../eeg_ecg_study/results/primary/phase6i_table_C_exp2_modality_contrasts.csv) · [Experiment 3 comparisons](../eeg_ecg_study/results/primary/phase6i_table_C_exp3_modality_contrasts.csv)

The [repository verifier](verification/verify.py) checks the primary tables and, with the original files, reconstructs participant scores from saved predictions. For this review I also checked the individual differences, signed-rank statistics, Holm adjustments and the numerical inputs for the presentation figures. The examples in the README and faculty brief use unrounded source values before rounding for display.

I checked the [secondary pooled analysis](../eeg_ecg_study/results/secondary_pooled/) separately against its saved predictions and inference records. It uses the same 464 trials in a separate modelling analysis. Its 43 experiment-specific participant groups may include people who took part in both experiments. Two of its 12 comparisons passed Holm correction. Both favoured the combined support vector machine over cardiac features alone. These tests and predictions are excluded from the primary counts above.

The checks used existing outputs. I matched the confidence limits and raw p-values to the saved inference records without rerunning the bootstrap or calculating new raw p-values. The [historical limitations](known_limitations.md) still apply.
