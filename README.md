# Design and Evaluation of a Design Science-Based Multimodal Adaptive Learning Framework Using Physiological Signals and Learning Behaviour Data

**Saugat Timalsina · Caldwell University · Faculty review edition**

Would a second sensor help classify the viewing instruction for a new participant watching familiar educational videos? This project uses Design Science Research Methodology (DSRM) to study that design decision. It pairs a completed offline EEG and cardiac comparison with a separate software framework for deciding when observations can be combined.

**[Faculty brief](docs/PROFESSOR_VEKSLER_HANDOFF.md)** · [Research overview](docs/research_overview.md) · [Study code](eeg_ecg_study/) · [Frozen results](eeg_ecg_study/results/primary/) · [Framework](dsrm_framework/) · [Verification guide](reproducibility/)

## What the study found

The answer varied by experiment, classifier and comparator. **None of the 24 planned fusion contrasts passed the within-experiment Holm correction at 0.05.** This leaves room for meaningful gains and losses. It does not establish equivalence.

| BBBD experiment | Retained viewers | Trials | Attend / Distract | Frozen evidence |
|---|---:|---:|---:|---|
| E2, incidental learning | 25 | 250 | 125 / 125 | [Cohort](eeg_ecg_study/results/primary/phase6i_table_A_exp2_data.csv) · [Scores](eeg_ecg_study/results/primary/phase6i_table_B_exp2_performance.csv) · [Contrasts](eeg_ecg_study/results/primary/phase6i_table_C_exp2_modality_contrasts.csv) |
| E3, intentional learning | 18 | 214 | 107 / 107 | [Cohort](eeg_ecg_study/results/primary/phase6i_table_A_exp3_data.csv) · [Scores](eeg_ecg_study/results/primary/phase6i_table_B_exp3_performance.csv) · [Contrasts](eeg_ecg_study/results/primary/phase6i_table_C_exp3_modality_contrasts.csv) |

For example, adding cardiac features to an EEG support vector machine changed mean balanced accuracy by **−7.60 percentage points** in E2 (pointwise 95% paired interval −14.00 to −1.60) and **+2.31** in E3 (−1.85 to +6.48). The E2 interval excludes zero, but the adjusted signed-rank p-value is 0.430. The intervals and tests answer different questions. See both contrast tables above.

![Mean participant balanced accuracy and macro-F1 by experiment, classifier and representation, with pointwise bootstrap intervals](eeg_ecg_study/results/presentation/phase6k_primary_performance_4panel.png)

## How to read the comparison

Each [central 120-second window](eeg_ecg_study/bbbd_phase5/src/bbbd_phase5/feature_pipeline.py) supplies [12 regional spectral features](eeg_ecg_study/bbbd_phase5/config/eeg_feature_extraction_v2.json), three cardiac summaries (mean HR, RMSSD, SDNN), or their 15-feature concatenation. The [V2 freeze](eeg_ecg_study/bbbd_phase5/outputs/logs_v2/phase5_v2_final_scientific_freeze.json) controls the inputs.

[Phase 6](eeg_ecg_study/Phase6_ML/scripts/) tuned support vector machines, Random Forest and k-nearest neighbors by inner leave-one-subject-out validation. Outer folds held out entire participants. Each participant contributes equally to balanced accuracy, macro-F1 and paired fusion differences. Random Forest ran unscaled, a documented protocol departure. [Methods and inference](docs/methodology.md)

The target is assigned Attend versus Distract. Session order, repetition and concurrent subtraction limit interpretation. The study cannot establish attention measurement, transfer to unseen videos or learning benefit. See [scientific limitations](docs/scientific_limitations.md). Keep the [pooled sensitivity analysis](eeg_ecg_study/results/secondary_pooled/) separate because cross-experiment identity is unresolved.

## Inspect the evidence

From the repository root with Python 3.11 or later, run

```sh
python3 -B reproducibility/verification/verify.py
(cd dsrm_framework && python3 -B -m unittest discover -s tests)
```

The [custodian audit](reproducibility/known_limitations.md) checked **4,176 held-out predictions** against frozen trial keys and participant scores. These are repeated model outputs on the same trials. Private row files stay outside Git. The recovered extraction code explains the method, but the complete historical signal-to-feature run remains unverified.

[Offline Contracts v0.3](dsrm_framework/architecture/) provides bounded adapters, timing and validity checks, synthetic features and ordered assembly. Its software checks establish no physiological interpretation or educational effectiveness. Independent transfer evaluation remains incomplete. There is no deployed adaptive-learning platform.

## Access, credit and status

Obtain BBBD from [Madsen, Kuppa and Parra on Zenodo](https://doi.org/10.5281/zenodo.22968459). See [data layout, attribution and terms](docs/data_availability.md). Cite this software with [CITATION.cff](CITATION.cff) and the commit used. No general software license is granted here.

[Publication and presentation record](publications/) · [AI assistance](docs/ai_assistance.md) · [Release QA](reproducibility/QA.md) · [File hashes](RELEASE_MANIFEST.csv) · [Source map](SOURCE_TO_RELEASE_MAP.csv)
