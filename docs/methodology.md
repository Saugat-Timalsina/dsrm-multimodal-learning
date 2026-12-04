# Methods and inferential target

For each classifier and metric, estimate the participant-average change from adding a sensor on the same evaluated trials. Each representation receives its own training-only tuning. This comparison includes the effect of re-tuning.

## Signal processing

The [shared pipeline](../eeg_ecg_study/bbbd_phase5/src/bbbd_phase5/feature_pipeline.py) ends common support at the earliest of EEG duration, released heart-rate duration and last released R peak. Center a half-open 120 s interval there. V1 uses ceiling sample indices with a small epsilon. The recovered V2 crop uses ceiling without it. The November verification reports matching retained indices.

* **Cardiac.** Average released 128 Hz heart rate. Difference in-window R-peak times. Keep RR intervals from 0.30 through 2.00 s, requiring at least 30 and at least 80% valid. SDNN uses sample SD. RMSSD uses successive differences only across originally adjacent valid intervals. Both use milliseconds. No new R detector was fitted. See the [RR rule](../eeg_ecg_study/bbbd_phase5/config/rr_qc_rule.json).
* **EEG.** The [V2 builder](../eeg_ecg_study/bbbd_phase5/scripts/14_build_phase5_v2_features.py) reads derivative BDF, reuses archived window coordinates and copies cardiac values. For each of 64 channels at 128 Hz, use one-sided mean Welch density on volt samples with constant detrending, Hann segments of 512 samples, 256 overlap and 512-point FFT. Integrate by trapezoids over inclusive 4–8, 8–13 and 13–30 Hz. V1 stopped theta and alpha one frequency bin early. Take log10 before averaging over [frontal, central, parietal and occipital electrodes](../eeg_ecg_study/bbbd_phase5/config/eeg_channel_region_mapping.json). Script 14 emits the V2 specification from embedded settings.
* **Fusion.** Concatenate 12 EEG and three cardiac values before modeling. No extraction-stage normalization. All primary representations share keys.

## Participant separation and tuning

Hold one participant out per experiment. For each candidate, rotate validation over the remaining participants. Maximize mean inner balanced accuracy, then macro-F1, then use [grid order](../eeg_ecg_study/results/support/phase6c_grid_order.json). Refit on the outer training set. Score its untouched participant once per trial.

| Family | Search and preprocessing |
|---|---|
| [RBF SVM](../eeg_ecg_study/Phase6_ML/scripts/phase6d_svm_final.py) | C in 0.1, 1, 10, 100 and gamma in scale, 0.01, 0.1. Fit StandardScaler on each training split. |
| [Random Forest](../eeg_ecg_study/Phase6_ML/scripts/phase6e_rf_final.py) | 300 bootstrap trees, square-root feature sampling, seed 2026. Depth unrestricted, 5 or 10 and minimum leaf size 1, 2 or 4. **Unscaled**, departing from the general Phase 4D rule. |
| [kNN](../eeg_ecg_study/Phase6_ML/scripts/phase6f_knn_final.py) | Euclidean distance, odd k from 3 through 11, uniform or distance weights. Fit StandardScaler within training splits. |

## Uncertainty

Average class recalls for balanced accuracy and class F1 values for macro-F1 within participant. Give each participant equal weight. Subtract each unimodal score from fusion within participant. The [6G and 6H records](../eeg_ecg_study/results/support/) specify 10,000 participant percentile resamples, seed 2026. Contrast intervals resample paired differences. The 95% intervals are pointwise.

Two-sided Wilcoxon signed-rank tests use differences rounded to 12 decimals for ranks and zero detection only, discard zeros, use automatic method selection and no continuity correction. Holm adjusts the 12 tests per experiment (three models × two metrics × two comparators). The test concerns signed ranks, whereas the intervals summarize means. There is no planned primary EEG versus cardiac test.
