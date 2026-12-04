# Phase 5 V2 — Final Scientific Freeze

## Status

**FINAL SCIENTIFIC FREEZE — READY FOR PHASE 6**

Phase 5 V2 supersedes the earlier Phase 5 V1 non-derivative EEG
implementation.

## Frozen Empirical Inputs

### Experiment 2

- Participants: 25
- Rows: 250
- Attend: 125
- Distract: 125
- EEG source: released derivative EEG BDF
- Feature-table SHA-256:
  `e9c05aded26efd92b06f4cf4501369860a16042ba0a3413f8f91d67142c7da48`

### Experiment 3

- Participants: 18
- Rows: 214
- Attend: 107
- Distract: 107
- EEG source: released derivative EEG BDF
- sub-17 Stim-02 excluded from both conditions
- Feature-table SHA-256:
  `bb311bb7f2372e0a3244847222422c948c634064a5d464d635df4569ab7e34f1`

## Frozen Features

EEG:
- 12 regional log-band-power features
- theta: 4–8 Hz
- alpha: 8–13 Hz
- beta: 13–30 Hz
- full inclusive band integration
- frontal, central, parietal, occipital regions

ECG:
- mean HR
- RMSSD
- SDNN

Fusion:
- early feature-level concatenation
- 15 total predictors

## Evaluation

Phase 6 restarts from scratch.

Models:
- SVM
- Random Forest
- kNN

Evaluation:
- nested subject-independent LOSO
- balanced accuracy
- macro-F1

All preliminary Phase 6 engineering-validation scores are excluded from
the empirical results and must not be reused for final hyperparameter
selection.

## Construct Validity

Attend/Distract represents the BBBD experimental condition.

Attentive always occurs before Distracted, and Distracted involves
repeated viewing plus the descending-subtraction task. Therefore the
target is inseparable from repetition, session-order, habituation, and
arithmetic-task effects.

## DSRM Scope

The offline archival-data experiment evaluates physiological
state-estimation components and multimodal feasibility. It does not
validate a real-time closed-loop adaptive-learning system.

## Final Manifest

`C:\Users\Dell\Desktop\bbbd_phase5\outputs\logs_v2\phase5_v2_final_scientific_freeze.json`

Manifest SHA-256:

`94d21acc379ea5f70e87ac70878768857a882aa2862874d4069074f142f642e3`
