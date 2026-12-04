# Design and Evaluation of a Design Science-Based Multimodal Adaptive Learning Framework Using Physiological Signals and Learning Behaviour Data

**Saugat Timalsina · Caldwell University**

My research focuses on how to use physiological signals and learning behaviour in an adaptive learning framework. I use Design Science Research Methodology (DSRM) to develop and evaluate the framework in stages.

I started with a practical question. If I already have EEG recordings, how much do I gain by adding cardiac features? I also asked the reverse question, since a combined model could improve on cardiac features alone and still perform worse than EEG alone.

**[Faculty brief](docs/PROFESSOR_VEKSLER_HANDOFF.md)** · [Research overview](docs/research_overview.md) · [Study code](eeg_ecg_study/) · [Frozen results](eeg_ecg_study/results/primary/) · [Framework](dsrm_framework/) · [Verification guide](reproducibility/)

## EEG and cardiac features during educational videos

I used Experiments 2 and 3 from the Brain, Body, and Behavior Dataset (BBBD). The task was to classify whether a participant had been instructed to **Attend** or **Distract** while watching a video. I kept the experiments separate because they differed in how participants were asked to learn from the videos.

| BBBD experiment | Retained viewers | Trials | Attend / Distract | Frozen evidence |
|---|---:|---:|---:|---|
| E2, incidental learning | 25 | 250 | 125 / 125 | [Cohort](eeg_ecg_study/results/primary/phase6i_table_A_exp2_data.csv) · [Scores](eeg_ecg_study/results/primary/phase6i_table_B_exp2_performance.csv) · [Contrasts](eeg_ecg_study/results/primary/phase6i_table_C_exp2_modality_contrasts.csv) |
| E3, intentional learning | 18 | 214 | 107 / 107 | [Cohort](eeg_ecg_study/results/primary/phase6i_table_A_exp3_data.csv) · [Scores](eeg_ecg_study/results/primary/phase6i_table_B_exp3_performance.csv) · [Contrasts](eeg_ecg_study/results/primary/phase6i_table_C_exp3_modality_contrasts.csv) |

## What changed when I combined the signals?

For the support vector machine, adding cardiac features to EEG lowered mean balanced accuracy by **7.60 percentage points** in E2 and raised it by **2.31 points** in E3. The corresponding 95% paired bootstrap intervals were −14.00 to −1.60 and −1.85 to +6.48 points. In E2, the interval excluded zero, but the Holm-adjusted p-value for the signed-rank test was 0.430.

Across both experiments, **none of the 24 planned comparisons met the 0.05 threshold after Holm correction within each experiment**. I found no consistent advantage to combining the signals under this protocol. The intervals still allow for gains or losses that could matter in practice.

![Mean participant balanced accuracy and macro-F1 by experiment, classifier and representation, with pointwise bootstrap intervals](eeg_ecg_study/results/presentation/phase6k_primary_performance_4panel.png)

## Study design

I used one [central 120-second window](eeg_ecg_study/bbbd_phase5/src/bbbd_phase5/feature_pipeline.py) per trial. I compared [12 regional EEG features](eeg_ecg_study/bbbd_phase5/config/eeg_feature_extraction_v2.json), three cardiac features (mean heart rate, RMSSD and SDNN), and all 15 features together. The [final V2 record](eeg_ecg_study/bbbd_phase5/outputs/logs_v2/phase5_v2_final_scientific_freeze.json) identifies the inputs used for modelling.

I evaluated support vector machines, Random Forest and k-nearest neighbours using nested leave-one-subject-out cross-validation. I tuned each model on the training participants and gave each held-out participant equal weight when averaging balanced accuracy and macro-F1. One departure from my protocol was that Random Forest used unscaled features. The [methods](docs/methodology.md) give the full settings and statistical tests.

The distinction between the viewing instruction and attention matters here. Attend always came first. During Distract, participants saw the material again and performed a subtraction task. These differences limit what I can infer about attention or learning. I also report a [secondary pooled analysis](eeg_ecg_study/results/secondary_pooled/), with [limitations](docs/scientific_limitations.md) on identifying participants across experiments.

## How this fits into the framework

The comparison raised a related design question. If a model expects two signals, what should happen when one is missing or the recordings cannot be aligned? [Offline Contracts v0.3](dsrm_framework/architecture/) implements rules for checking timing, validity and the origin of each input before combining features. The examples use synthetic observations.

I have not completed the independent transfer evaluation, deployed the framework in a learning environment or tested whether it improves learning outcomes.

## Checking the results

From the repository root with Python 3.11 or later, run

```sh
python3 -B reproducibility/verification/verify.py
(cd dsrm_framework && python3 -B -m unittest discover -s tests)
```

The [verification record](reproducibility/known_limitations.md) covers **4,176 held-out predictions** across models and feature sets. Several predictions refer to the same trial. I have kept individual records out of the repository. The aggregate tables can be checked here. Reproducing the entire extraction from the original recordings remains an open issue.

## Access, credit and status

Obtain BBBD from [Madsen, Kuppa and Parra on Zenodo](https://doi.org/10.5281/zenodo.22968459). See [data layout, attribution and terms](docs/data_availability.md). Cite this software with [CITATION.cff](CITATION.cff) and the commit used. No general software license is granted here.

[Publication and presentation record](publications/) · [AI assistance](docs/ai_assistance.md) · [Release QA](reproducibility/QA.md) · [File hashes](RELEASE_MANIFEST.csv) · [Source map](SOURCE_TO_RELEASE_MAP.csv)
