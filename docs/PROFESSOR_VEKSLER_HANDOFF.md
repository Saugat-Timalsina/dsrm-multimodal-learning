# EEG and cardiac feature fusion in BBBD

**Saugat Timalsina · Notes for Professor Veksler · 3 December 2026**

Professor Veksler,

I’d like your feedback on whether the EEG and cardiac comparison can stand on its own as a paper. My proposed focus is how much a second signal changes classification for a new participant watching the same set of educational videos.

There is already work on classification and synchrony in BBBD. What I think is worth reporting here is the paired comparison. For each participant, I can show how much performance changed relative to EEG alone and relative to cardiac features alone, using the same trials in each comparison.

## What I compared

I analysed Experiment 2 (25 participants, 250 trials) and Experiment 3 (18 participants, 214 trials) separately. Each trial contributed one central 120-second window. I compared 12 regional EEG features, three cardiac features and their 15-feature combination.

I used nested leave-one-subject-out cross-validation for the RBF support vector machine (SVM), Random Forest and Euclidean k-nearest neighbours (kNN). I selected settings by mean inner-fold balanced accuracy, breaking ties by macro-F1 and then the prespecified grid order. SVM and kNN used training-fold standardisation. Random Forest ran unscaled, which differs from the general rule in my protocol.

## Results

Each participant has equal weight in the means below. The first three columns of scores report balanced accuracy. The last reports macro-F1 for the combined model.

| Experiment and model | EEG balanced accuracy | Cardiac | Fusion | Fusion macro-F1 |
|---|---:|---:|---:|---:|
| E2 SVM | .652 | .596 | .576 | .471 |
| E2 Random Forest | .584 | .540 | .620 | .532 |
| E2 kNN | .560 | .544 | .564 | .495 |
| E3 SVM | .598 | .537 | .621 | .530 |
| E3 Random Forest | .593 | .579 | .565 | .463 |
| E3 kNN | .552 | .610 | .510 | .432 |

In E2, Random Forest gained 8.0 percentage points over cardiac features alone (95% paired bootstrap interval +0.8 to +15.6, adjusted p = .813). In the same experiment, the SVM lost 7.6 points relative to EEG alone (−14.0 to −1.6, adjusted p = .430).

**None of the 24 planned comparisons reached significance** after Holm correction for the 12 two-sided signed-rank tests in each experiment. The intervals are pointwise. I would report the size and uncertainty of each change and avoid drawing a conclusion of equivalence.

## Where I would limit the claims

The outcome was the assigned viewing condition. Attend always preceded Distract, and the second viewing included a subtraction task. That makes it difficult to separate attention from order, repetition and task demands. I would keep the pooled analysis secondary because I cannot establish whether matching identifiers across experiments refer to the same people.

The saved trial records and participant scores agree across 4,176 predictions. I can document the final inputs and results, but I cannot authenticate every original signal file, the exact V2 extraction run or each early cohort exclusion.

The broader DSRM framework is still at the offline stage. Version 0.3 checks whether inputs can be combined and demonstrates the process with synthetic data. Independent transfer evaluation is pending. I have no evidence yet of an effect on learning.

## Questions for discussion

1. Is the paired comparison a sufficient contribution given the existing BBBD literature? Would you frame the paper around the decision to collect a second signal?
2. Are the limitations above adequately addressed, or would you want further evidence before drafting?
3. I’m considering the *Journal of Educational Data Mining* (JEDM) first and the *Journal of Learning Analytics* (JLA) as a backup. Does that order make sense?

I’d also like to discuss authorship, any overlap with earlier poster material, and what we can share for review. Ethics, licensing and disclosure requirements still need to be settled before submission.

## Code and results

[Shared extractor](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/bbbd_phase5/src/bbbd_phase5/feature_pipeline.py) · [V2 builder](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/bbbd_phase5/scripts/14_build_phase5_v2_features.py) · [Training and inference](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/tree/main/eeg_ecg_study/Phase6_ML/scripts) · [Methods](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/docs/methodology.md) · [E2 scores](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/results/primary/phase6i_table_B_exp2_performance.csv) · [E3 scores](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/results/primary/phase6i_table_B_exp3_performance.csv) · [E2 contrasts](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/results/primary/phase6i_table_C_exp2_modality_contrasts.csv) · [E3 contrasts](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/eeg_ecg_study/results/primary/phase6i_table_C_exp3_modality_contrasts.csv) · [Figures](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/tree/main/eeg_ecg_study/results/presentation) · [Verification](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/reproducibility/README.md) · [Framework](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/main/dsrm_framework/README.md)
