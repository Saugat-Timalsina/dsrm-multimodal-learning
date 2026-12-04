# What I could verify from the original records

Phase 5 covered feature extraction. V1 refers to the first tables and V2 to the revised tables used for modelling in Phase 6. E2 and E3 are the two BBBD experiments. The [protocol history](../eeg_ecg_study/protocols/) explains the changes.

The November 30 final Phase 5 verification supersedes earlier recovery inventories. [Protocol fingerprints](manifests/protocols.csv), [historical comparisons](manifests/Historical_Hash_Comparison.csv) and [source controls](manifests/source_controls.csv) identify the records. Paths in the historical comparison are relative to the original `bbbd_phase5` folder. Historical digests refer to original bytes.

| Status | Evidence and boundary |
|---|---|
| VERIFIED | All 26 recovered paths matched the historical comparison (21 distinct digests). Both final feature CSVs, the freeze JSON and note match the downstream copies. V2 QC reports 250 E2 and 214 E3 passing rows. |
| VERIFIED | The check against the original files joined each prediction to its experiment, participant, session, condition, trial and recorded holdout. E2 has 2,250 rows and E3 has 1,926 across nine model and representation combinations. Total 4,176. All 387 participant score pairs and 18 aggregate performance rows reconcile. The recorded inner audit covers 906 ordered holdout pairs. These are saved-record checks. |
| VERIFIED | All 24 primary contrasts match the inference records (6H), including stored intervals and signed-rank records. Holm arithmetic from stored raw p-values gives zero rejections. The primary reports (6I), pooled reports (6J) and presentation materials (6K) match their respective output hashes. |
| PARTIAL | The recovered V2 implementation, QC, settings and carry-forward history explain the output. Freeze-time bindings for the exact V2 builder, invocation, installed environment and all source signal bytes are missing. Current source hashes cannot fill this gap. |
| UNVERIFIED | End-to-end historical reproduction, original person-specific 4B adjudications, completeness against the original workstation, identity across experiments and independent transfer remain open. |
| CONTRADICTED | Two missing E3 derivatives, 216 final E3 rows, non-derivative final EEG and universal scaling each conflict with recorded execution. One missing derivative caused two paired exclusions. Random Forest was unscaled. |

The repository verifier checks saved scores and Holm arithmetic. The [additional numerical review](QA.md) also checked paired differences and signed-rank statistics. Bootstrap intervals and raw Wilcoxon p-values were checked against the original outputs. Neither check regenerated the bootstrap distributions, raw p-values, learned predictions or plots. The compact framework distribution has separate integrity metadata and tests. Its acceptance history applies to the original bounded implementation.


## Additional source checks

The verification script also compares the builder’s embedded region lists to the recovered mapping, reconciles retained V1 window and cardiac values against V2, and checks the recorded model grids, feature order and scaling. All 466 historical RR checks passed. All 464 retained derivative EEG QC records report 64 channels at 128 Hz and 15,360 samples. The empty historical script numbered 15b contained no implementation and is omitted.

Frozen copies retain original line endings. Git whitespace diagnostics flag Windows carriage returns and terminal blank lines in the two Phase 5 amendment notes. These bytes are part of the historical digests.
