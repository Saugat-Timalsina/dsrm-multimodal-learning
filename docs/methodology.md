# EEG and cardiac classification methods

I compared three ways of representing the same trial, using EEG alone, cardiac features alone and both together. For each classifier, I measured the change in performance for each held-out participant when I added the second set of features. I tuned each representation separately, so the comparison includes the effect of tuning.

## Which files entered the analysis?

I call the first extraction **V1** and the revised extraction **V2**. Both belong to Phase 5, when I prepared the feature tables. Phase 6 used V2 for all model comparisons. The [protocol history](../eeg_ecg_study/protocols/) explains why the number of trials fell from 466 to 464. These labels are independent of the dataset release and the offline framework version.

## Selecting a common window

The EEG recording, heart-rate series and R-peak timestamps did not always cover exactly the same duration. The [extraction code](../eeg_ecg_study/bbbd_phase5/src/bbbd_phase5/feature_pipeline.py) takes the earliest of their three end times, then centres a 120-second window within the common interval. The window includes its start and excludes its end.

V1 subtracted a small numerical tolerance before rounding sample indices up. The recovered V2 code rounds up directly. The November check found that both rules gave the same indices for the retained windows.

## Cardiac features

I used the heart-rate series and R-peak timestamps supplied with BBBD. Mean heart rate is the arithmetic mean of the 128 Hz samples in the window. Successive R-peak timestamps give the RR intervals.

The [quality rule](../eeg_ecg_study/bbbd_phase5/config/rr_qc_rule.json) accepts intervals from 0.30 to 2.00 seconds, inclusive. A window needs at least 30 valid intervals, and at least 80% of its intervals must be valid.

* **SDNN** (standard deviation of normal-to-normal intervals) is the sample standard deviation of the valid intervals.
* **RMSSD** (root mean square of successive differences) is the square root of the mean squared difference between successive valid intervals. If an invalid interval separates two valid ones, the calculation skips that pair.

Both measures are in milliseconds.

## EEG features and early fusion

The [V2 code](../eeg_ecg_study/bbbd_phase5/scripts/14_build_phase5_v2_features.py) uses the processed EEG recordings in the BBBD `derivatives` folder and retains the V1 window coordinates and cardiac values. It estimates one-sided power spectral density for each of 64 channels sampled at 128 Hz. Welch’s method uses samples in volts, constant detrending, a 512-sample Hann window, 256 samples of overlap, a 512-point FFT and mean averaging.

V2 integrates power by the trapezoidal rule over 4–8, 8–13 and 13–30 Hz, including both endpoints. In V1, the theta and alpha integrals stopped one frequency bin early. The V2 script writes the configuration from the settings in the code.

For each band, I used the base-10 logarithm of channel power and averaged it within the [frontal, central, parietal and occipital regions](../eeg_ecg_study/bbbd_phase5/config/eeg_channel_region_mapping.json). This gave 12 EEG features. For early fusion, I appended the three cardiac features. There was no normalisation at extraction.

## Training and evaluation

I analysed each experiment separately. In each outer fold, I held out all trials from one participant. Within the remaining group, I held out each participant in turn to select the model settings. I used mean inner-fold balanced accuracy first, then macro-F1 to break ties. If a tie remained, I used the first setting in the [prespecified grid](../eeg_ecg_study/results/support/phase6c_grid_order.json).

I then refitted the selected model on all outer training participants and predicted the condition for each trial of the held-out participant.

| Classifier | Settings |
|---|---|
| [RBF SVM](../eeg_ecg_study/Phase6_ML/scripts/phase6d_svm_final.py) | C was 0.1, 1, 10 or 100. Gamma was `scale`, 0.01 or 0.1. |
| [Random Forest](../eeg_ecg_study/Phase6_ML/scripts/phase6e_rf_final.py) | 300 bootstrap trees, square-root feature sampling and seed 2026. Maximum depth was unrestricted, 5 or 10. Minimum leaf size was 1, 2 or 4. |
| [kNN](../eeg_ecg_study/Phase6_ML/scripts/phase6f_knn_final.py) | Euclidean distance with 3, 5, 7, 9 or 11 neighbours and uniform or distance weights. |

For SVM and kNN, the scaler was fitted separately on each training split, including the final outer refit. **Random Forest used unscaled inputs.** This differed from the general standardisation rule in my original analysis protocol (Phase 4D).

## Participant scores and uncertainty

I calculated balanced accuracy as the mean of the two class recalls and macro-F1 as the mean of the two class F1 scores. I averaged each metric across participants with equal weight. For each participant, I subtracted the EEG-only score and the cardiac-only score separately from the combined score. Positive differences favour fusion.

The [performance and inference records](../eeg_ecg_study/results/support/) specify 10,000 participant bootstrap resamples with seed 2026. For each contrast, the bootstrap resampled the paired differences. The reported 95% percentile intervals apply to individual estimates.

For the two-sided Wilcoxon signed-rank tests, the code rounds differences to 12 decimal places when identifying zeros and assigning ranks. It drops zeros, uses automatic method selection and applies no continuity correction. The mean differences and bootstrap intervals use unrounded values.

I applied Holm correction separately within each experiment. Each family contained 12 comparisons across three classifiers, two metrics and two single-signal baselines. A direct EEG versus cardiac test was outside the primary analysis.
