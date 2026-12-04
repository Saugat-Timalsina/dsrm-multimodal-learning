# EEG and cardiac condition classification

I kept the original script names so that the analysis can be followed from cohort selection through reporting. The [protocol history](protocols/) explains what changed between V1 and V2. The [methods](../docs/methodology.md) describe the final analysis.

| Stage | Where to inspect | Role |
|---|---|---|
| Readiness | [4B QC](protocols/bbbd_phase4b_qc_v2.py) | Checks source availability. Original adjudication exports are missing. |
| V1 | [Shared extractor](bbbd_phase5/src/bbbd_phase5/feature_pipeline.py), [scripts 01–12](bbbd_phase5/scripts/), [region map and RR rules](bbbd_phase5/config/) | Common windows, non-derivative EEG, cardiac summaries and historical QC |
| V2 | [Source comparison](bbbd_phase5/scripts/13_eeg_source_sensitivity_audit.py), [builder](bbbd_phase5/scripts/14_build_phase5_v2_features.py), [validation](bbbd_phase5/scripts/15_validate_phase5_v2.py), [freeze](bbbd_phase5/outputs/logs_v2/) | Derivative EEG, corrected integration, retained V1 cardiac values and one paired exclusion |
| Training | [6A–6F](Phase6_ML/scripts/), [ordered grids and run records](results/support/) | Integrity, outer and inner splits, then separate SVM, RF and kNN searches |
| Inference | [Metrics](Phase6_ML/scripts/phase6g_metrics.py), [contrasts](Phase6_ML/scripts/phase6h_modality_inference.py), [reporting](Phase6_ML/scripts/phase6i_primary_reporting.py) | Participant summaries, paired tests and frozen primary outputs |
| Evidence | [Primary tables and figures](results/primary/), [combined panels](results/presentation/), [secondary pooled results](results/secondary_pooled/) | Tables A, B and C give cohorts, performance and contrasts. Presentation panels re-express primary results. |

The V1 archive manifest describes superseded inputs. Historical paths and references to withheld files remain in frozen records. I keep the individual V2 feature rows and predictions outside GitHub. Use the [read-only guide](../reproducibility/) first. Some historical scripts create directories even on import.
