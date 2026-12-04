# Protocol history and amendments

I have summarised the decisions that affected the analysis below. The original documents remain in my project files. Their filenames and checksums are in the [protocol register](../../reproducibility/manifests/protocols.csv).

## From the first feature tables to the final analysis

E2 and E3 refer to Experiments 2 and 3 in the source dataset. V1 and V2 refer to successive versions of the features I extracted during Phase 5. I made the following changes before the final classifier evaluation.

* **EEG source.** V1 used the EEG files outside the dataset’s `derivatives` folder. V2 used the processed files inside it. Both sets came from BBBD.
* **Frequency bands.** V1 stopped the theta and alpha integrals at 7.75 and 12.75 Hz. V2 includes the intended upper endpoints of 8 and 13 Hz. Beta remained 13–30 Hz.
* **Matched trials.** One E3 Distract recording lacked a processed EEG file. I removed the corresponding Attend trial as well. The participant remained in the cohort. The retained trials kept their V1 windows and cardiac features.

| Experiment | V1 trials | V2 trials used for modelling | V2 participants |
|---|---:|---:|---:|
| E2 | 250 | 250 | 25 |
| E3 | 216 | 214 | 18 |
| Total trials | 466 | 464 | Counted separately by experiment |

The [final feature manifest](../bbbd_phase5/outputs/logs_v2/phase5_v2_final_scientific_freeze.json) records the files used in Phase 6. A freeze preserves a reference copy and its checksum. It does not establish that every earlier processing step can be repeated exactly.

## Project phases

| Decision | Consequence for interpretation |
|---|---|
| 4A dataset inspection | The public archive supports paired viewing instructions and matched EEG and cardiac products in E2/E3. Other experiments answer different questions. |
| 4B readiness | Of 31 E2 and 29 E3 candidates, the subsequent frozen rosters retained 25 and 18. The [QC program](bbbd_phase4b_qc_v2.py) describes checks. I could not recover the original individual decisions or the corrected cohort record, so the reasons for each early exclusion remain uncertain. |
| 4C features and windows | One aligned central interval per trial keeps cardiac summaries and spectral estimates on common support. Duration was fixed in advance. |
| 4D empirical protocol | Separate experiments, matched observations, nested participant splits and planned fusion comparisons. Random Forest ran without the scaling specified by the general rule. |
| 4E architecture | A distinct modular design, mapped to [implemented interfaces](../../dsrm_framework/architecture/). |
| Phase 5 amendments | The [source comparison](../bbbd_phase5/outputs/amendment_eeg_source/) matched the two EEG file types on 465 trials. This counts files available for comparison before the paired exclusion. The document named EEG source decision chiefly discusses band integration. Consult the source comparison and final freeze together. |
| Phase 6 freeze | The [primary report](../results/primary/) controls numerical claims. The pooled exercise remains secondary. |

Historical “pending” labels describe intermediate stages. Neither the V1 general configuration nor a handoff reporting 216 E3 rows defines the final analysis.
