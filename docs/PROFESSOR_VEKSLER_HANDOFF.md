# Professor Veksler · Faculty review brief

**Decision requested.** Is a paper on the incremental value of a second sensor justified for educational data mining, given the limits of the assigned viewing condition?

Saugat Timalsina completed separate BBBD Attend versus Distract analyses for E2 (25 viewers, 250 trials) and E3 (18 viewers, 214 trials). The proposed contribution is a matched estimate of gains and losses from sensor addition under participant holdout. Earlier BBBD classification and synchrony work limits priority claims.

One central 120 s window per trial supplied 12 regional EEG log powers, three cardiac summaries or all 15 together. Nested participant LOSO tuned RBF SVM, Random Forest and Euclidean kNN by inner mean balanced accuracy, then macro-F1 and grid order. SVM and kNN used training-only scaling. RF ran unscaled despite the general protocol rule.

| Experiment and model | EEG balanced accuracy | Cardiac | Fusion | Fusion macro-F1 |
|---|---:|---:|---:|---:|
| E2 SVM | .652 | .596 | .576 | .471 |
| E2 Random Forest | .584 | .540 | .620 | .532 |
| E2 kNN | .560 | .544 | .564 | .495 |
| E3 SVM | .598 | .537 | .621 | .530 |
| E3 Random Forest | .593 | .579 | .565 | .463 |
| E3 kNN | .552 | .610 | .510 | .432 |

Each viewer has equal weight. **Zero of 24 planned contrasts passed Holm correction** across 12 two-sided signed-rank tests per experiment. For E2 Random Forest, fusion minus cardiac balanced accuracy was +8.0 points (pointwise 95% paired bootstrap +0.8 to +15.6, adjusted p=.813). E2 SVM fusion minus EEG was −7.6 points (−14.0 to −1.6, adjusted p=.430). Neither equivalence nor universal benefit follows. Keep pooled findings secondary because cross-experiment identity is unresolved.

The audit reconciled 4,176 saved predictions with trial keys and participant scores. Exact historical signal bytes, the V2 execution chain and individual early exclusions remain incompletely documented. Order, repetition and subtraction confound the instruction. Learning benefit is untested. Offline Contracts v0.3 demonstrates bounded validation and assembly on synthetic data. Transfer evaluation remains incomplete.

## Review materials

These links open the verified initial research snapshot on private GitHub. Repository access is required.

[Shared extractor](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/2f683ecc3051b6031c35b2d7de3c696fcd70cc5f/eeg_ecg_study/bbbd_phase5/src/bbbd_phase5/feature_pipeline.py) · [V2 builder](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/2f683ecc3051b6031c35b2d7de3c696fcd70cc5f/eeg_ecg_study/bbbd_phase5/scripts/14_build_phase5_v2_features.py) · [Training and inference](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/tree/2f683ecc3051b6031c35b2d7de3c696fcd70cc5f/eeg_ecg_study/Phase6_ML/scripts) · [Methods](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/2f683ecc3051b6031c35b2d7de3c696fcd70cc5f/docs/methodology.md) · [E2 scores](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/2f683ecc3051b6031c35b2d7de3c696fcd70cc5f/eeg_ecg_study/results/primary/phase6i_table_B_exp2_performance.csv) · [E3 scores](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/2f683ecc3051b6031c35b2d7de3c696fcd70cc5f/eeg_ecg_study/results/primary/phase6i_table_B_exp3_performance.csv) · [E2 contrasts](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/2f683ecc3051b6031c35b2d7de3c696fcd70cc5f/eeg_ecg_study/results/primary/phase6i_table_C_exp2_modality_contrasts.csv) · [E3 contrasts](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/2f683ecc3051b6031c35b2d7de3c696fcd70cc5f/eeg_ecg_study/results/primary/phase6i_table_C_exp3_modality_contrasts.csv) · [Figures](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/tree/2f683ecc3051b6031c35b2d7de3c696fcd70cc5f/eeg_ecg_study/results/presentation) · [Verification](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/2f683ecc3051b6031c35b2d7de3c696fcd70cc5f/reproducibility/README.md) · [Framework](https://github.com/Saugat-Timalsina/dsrm-multimodal-learning/blob/2f683ecc3051b6031c35b2d7de3c696fcd70cc5f/dsrm_framework/README.md)

## Before submission

1. Review the contribution against the nearest BBBD studies and decide whether the construct and provenance caveats are sufficient.
2. Consider JEDM first and JLA as backup. Confirm authorship, prior poster or proceedings overlap and any additional evidence required.
3. Resolve secondary-use ethics, row access, licensing, anonymization and AI disclosure. Authorize submission only after reviewing the complete manuscript separately.
