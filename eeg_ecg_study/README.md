# EEG and cardiac condition classification

Experiments 2 and 3 (E2 and E3) are two studies in the Brain, Body, and Behavior Dataset. The phase numbers describe my work on those data. Phase 4 covers planning and quality control (QC), Phase 5 covers feature extraction, and Phase 6 covers modelling and reporting.

**V1** is the original feature extraction. **V2** is the revised extraction used in every reported model comparison. The [protocol history](protocols/) explains the changes and the [methods](../docs/methodology.md) describe the final analysis. In the tables, ECG denotes the cardiac summaries derived from the supplied heart-rate series and R-peak times. EEG+ECG denotes their combination with EEG features.

### Finding a result in the original scripts

Letters identify steps within a phase. For example, 6H computes differences between feature sets, 6I reports the separate experiments, 6J covers the secondary pooled analysis and 6K prepares presentation figures.

| Stage | Where to inspect | Role |
|---|---|---|
| Readiness | [4B QC](protocols/bbbd_phase4b_qc_v2.py) | Checks source availability. The original exclusion decisions are missing. The suffix in this QC script is its own revision number. |
| V1 | [Shared extractor](bbbd_phase5/src/bbbd_phase5/feature_pipeline.py), [scripts 01–12](bbbd_phase5/scripts/), [region map and RR rules](bbbd_phase5/config/) | Common windows, the original EEG files, cardiac summaries and historical QC |
| V2 | [Source comparison](bbbd_phase5/scripts/13_eeg_source_sensitivity_audit.py), [builder](bbbd_phase5/scripts/14_build_phase5_v2_features.py), [validation](bbbd_phase5/scripts/15_validate_phase5_v2.py), [freeze](bbbd_phase5/outputs/logs_v2/) | Processed EEG from the dataset’s derivatives folder, corrected band integration, retained cardiac values and one paired exclusion |
| Training | [6A–6F](Phase6_ML/scripts/), [ordered grids and run records](results/support/) | Integrity, outer and inner splits, then separate SVM, RF and kNN searches |
| Inference | [Metrics](Phase6_ML/scripts/phase6g_metrics.py), [contrasts](Phase6_ML/scripts/phase6h_modality_inference.py), [reporting](Phase6_ML/scripts/phase6i_primary_reporting.py) | Participant summaries, paired tests and frozen primary outputs |
| Evidence | [Primary tables and figures](results/primary/), [combined panels](results/presentation/), [secondary pooled results](results/secondary_pooled/) | Tables A, B and C give cohorts, performance and contrasts. Presentation panels re-express primary results. |

A manifest lists files and their checksums so the exact copies can be identified. The V1 archive manifest describes superseded inputs. Historical paths and references to withheld files remain in frozen records. I keep the individual V2 feature rows and predictions outside GitHub. Use the [read-only guide](../reproducibility/) first. Some historical scripts create directories even on import.
