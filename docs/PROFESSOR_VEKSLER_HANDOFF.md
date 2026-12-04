# Combining EEG and cardiac features in the Brain, Body, and Behavior Dataset (BBBD)

**Saugat Timalsina · Notes for Professor Veksler · 3 December 2026**

Professor Veksler,

I’d like your feedback on whether the EEG and cardiac comparison can stand on its own as a paper. I want to focus on a specific question. For a new participant, how much does adding a second signal change how accurately a model identifies the assigned viewing condition (Attend or Distract)?

There is already work on classification and synchrony in BBBD. What I think is worth reporting here is the paired comparison. For each participant, I can show how much performance changed relative to EEG alone and relative to cardiac features alone, using the same trials in each comparison.

## What I compared

I analysed Experiment 2 (E2, 25 participants and 250 trials) and Experiment 3 (E3, 18 participants and 214 trials) separately. Each trial contributed one central 120-second window. I compared 12 regional EEG features, three cardiac features (mean heart rate and two measures of beat-to-beat variability) and their 15-feature combination.

The [protocol history](../eeg_ecg_study/protocols/) refers to my first feature tables as **V1**. Before the final model comparisons, I switched to the dataset’s processed EEG files and corrected the frequency band calculations. One processed E3 recording was missing. I excluded both viewings of that video for that participant, bringing E3 from 216 to 214 trials. I kept the original time windows and cardiac values for the remaining trials. **V2** refers to these final feature tables.

I held out one participant at a time for testing and used only the remaining participants for tuning. I used this nested leave-one-subject-out procedure for the radial basis function support vector machine (SVM), Random Forest and Euclidean k-nearest neighbours (kNN). I selected settings by mean inner-fold balanced accuracy, breaking ties by macro-F1 and then the prespecified grid order. SVM and kNN used training-fold standardisation. Random Forest ran unscaled, which differs from the general rule in my protocol.

## Results

Each entry gives **balanced accuracy / macro-F1**, averaged across participants and rounded to three decimals. Fusion combines EEG and cardiac features. The [E2](../eeg_ecg_study/results/primary/phase6i_table_B_exp2_performance.csv) and [E3](../eeg_ecg_study/results/primary/phase6i_table_B_exp3_performance.csv) tables include the intervals for both metrics.

| Experiment and classifier | EEG alone | Cardiac alone | Fusion |
|---|---:|---:|---:|
| E2 SVM | 0.652 / 0.566 | 0.596 / 0.497 | 0.576 / 0.471 |
| E2 Random Forest | 0.584 / 0.500 | 0.540 / 0.472 | 0.620 / 0.532 |
| E2 kNN | 0.560 / 0.480 | 0.544 / 0.490 | 0.564 / 0.495 |
| E3 SVM | 0.598 / 0.505 | 0.537 / 0.418 | 0.621 / 0.530 |
| E3 Random Forest | 0.593 / 0.513 | 0.579 / 0.501 | 0.565 / 0.463 |
| E3 kNN | 0.552 / 0.466 | 0.610 / 0.539 | 0.510 / 0.432 |

In E2, combining the signals raised mean balanced accuracy for Random Forest by 8.0 percentage points over cardiac features alone (95% paired bootstrap interval +0.8 to +15.6, Holm-adjusted p = 0.813). In the same experiment, the SVM lost 7.6 points relative to EEG alone (−14.0 to −1.6, adjusted p = 0.430).

**None of the 24 planned comparisons reached significance** after Holm correction for the 12 two-sided signed-rank tests in each experiment. Each interval describes one mean difference. The Holm correction applies to the tests. I would report the size and uncertainty of each change and avoid drawing a conclusion of equivalence.

## Where I would limit the claims

The outcome was the assigned viewing condition. Attend always preceded Distract, and the second viewing included a subtraction task. That makes it difficult to separate attention from order, repetition and task demands. In the [separate pooled analysis](../eeg_ecg_study/results/secondary_pooled/phase6j_table_C_pooled_modality_contrasts.csv), the combined SVM improved on cardiac features alone for both metrics after correction. I would keep this result secondary because I cannot establish whether matching identifiers across experiments refer to the same people.

The 464 trials each contributed nine predictions (three classifiers × three feature sets). The participant scores calculated from these 4,176 primary predictions match the saved scores. I can document the final inputs and results, but I cannot authenticate every original signal file, the exact V2 extraction run or each early cohort exclusion.

My broader project follows Design Science Research Methodology (DSRM). **Offline Contracts v0.3** is the version of the separate framework software included here. A contract specifies what information an input must contain and when the software may combine it with another input. The example uses synthetic data. The independent evaluation of how these rules transfer to new cases is still pending. I have no evidence yet of an effect on learning.

## Questions for discussion

1. Is the paired comparison a sufficient contribution given the existing BBBD literature? Would you frame the paper around the decision to collect a second signal?
2. Are the limitations above adequately addressed, or would you want further evidence before drafting?
3. I’m considering the *Journal of Educational Data Mining* (JEDM) first and the *Journal of Learning Analytics* (JLA) as a backup. Does that order make sense?

I’d also like to discuss authorship, any overlap with earlier poster material, and what we can share for review. Ethics, licensing and disclosure requirements still need to be settled before submission.

## Code and results

[Shared extractor](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/bbbd_phase5/src/bbbd_phase5/feature_pipeline.py) · [Final feature extraction](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/bbbd_phase5/scripts/14_build_phase5_v2_features.py) · [Training and inference](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/tree/main/eeg_ecg_study/Phase6_ML/scripts) · [Methods](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/docs/methodology.md) · [E2 scores](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/results/primary/phase6i_table_B_exp2_performance.csv) · [E3 scores](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/results/primary/phase6i_table_B_exp3_performance.csv) · [E2 contrasts](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/results/primary/phase6i_table_C_exp2_modality_contrasts.csv) · [E3 contrasts](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/results/primary/phase6i_table_C_exp3_modality_contrasts.csv) · [Figures](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/tree/main/eeg_ecg_study/results/presentation) · [Verification](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/reproducibility/README.md) · [Framework](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/dsrm_framework/README.md)
