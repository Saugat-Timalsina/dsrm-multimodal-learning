# Protocol history and amendments

I have summarised the decisions that affected the analysis below. The original documents remain in my project files. Their filenames and checksums are in the [protocol register](../../reproducibility/manifests/protocols.csv).

| Decision | Consequence for interpretation |
|---|---|
| 4A dataset inspection | The public archive supports paired viewing instructions and matched EEG and cardiac products in E2/E3. Other experiments answer different questions. |
| 4B readiness | Of 31 E2 and 29 E3 candidates, the subsequent frozen rosters retained 25 and 18. The [QC program](bbbd_phase4b_qc_v2.py) describes checks. I could not recover the original individual decisions or the corrected cohort record, so the reasons for each early exclusion remain uncertain. |
| 4C features and windows | One aligned central interval per trial keeps cardiac summaries and spectral estimates on common support. Duration was fixed in advance. |
| 4D empirical protocol | Separate experiments, matched observations, nested participant splits and planned fusion comparisons. The executed RF preprocessing differs from the general scaling rule. |
| 4E architecture | A distinct modular design, mapped to [implemented interfaces](../../dsrm_framework/architecture/). |
| Phase 5 amendments | V1 scheduled 250 and 216 rows. The [source comparison](../bbbd_phase5/outputs/amendment_eeg_source/) records 465 available pairs and one missing derivative. Removing the corresponding pair leaves 214 E3 rows. The document named EEG source decision chiefly discusses band integration. Consult the source comparison and final freeze together. |
| Phase 6 freeze | The [primary report](../results/primary/) controls numerical claims. The pooled exercise remains secondary. |

Historical “pending” labels describe intermediate stages. Neither the V1 general configuration nor a handoff reporting 216 E3 rows defines the final analysis.
