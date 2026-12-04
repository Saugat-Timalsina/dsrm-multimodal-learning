# Data sources and access

I used Experiments 2 and 3 from the *Brain, Body, and Behavior Dataset* by Jens Madsen, Nikhil Kuppa and Lucas Parra. The recordings are available from [Zenodo](https://zenodo.org/records/22968459). The authors describe the experiments in [Scientific Data](https://doi.org/10.1038/s41597-026-07215-1).

Version 1.1 is the Zenodo dataset release number. My labels V1 and V2 refer to [feature extraction revisions](../eeg_ecg_study/protocols/) within this project. The file paths and sizes in the original study inventory match Zenodo version 1.1. An earlier release shares the archive checksums, so I cannot determine which download supplied the original files. Some file sizes differ in a later release. For comparisons with these results, please record the version and checksums you use.

## Expected input layout

Extract Experiment 2 (E2) and Experiment 3 (E3) separately. In a disposable workspace put `data` beside `bbbd_phase5`. For each `experiment2` or `experiment3` directory retain the BIDS hierarchy. Below, BASE denotes `sub-XX_ses-YY_task-stimZZ`.

```text
sub-XX/ses-YY/eeg/BASE_eeg.bdf
derivatives/sub-XX/ses-YY/eeg/BASE_desc-eeg.bdf
derivatives/sub-XX/ses-YY/beh/BASE_desc-heartrate.tsv.gz
derivatives/sub-XX/ses-YY/beh/BASE_desc-rpeak_timestamps.tsv.gz
```

Keep the associated metadata and sidecars. The original participant selection decisions are a separate part of the study history.

## What I have included

The repository contains the analysis code, aggregate results, figures and records needed to check the reported summaries. Some configuration files and exclusion notes retain public BBBD participant codes so that the cohort and paired exclusion can be traced.

I have kept recordings, individual feature vectors, participant scores and trial predictions outside GitHub. The study codes can link those records back to the archive. Any request for individual records would need a separate review of the conditions for sharing them.

## Attribution and terms

Zenodo lists version 1.1 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please credit the dataset authors and identify any changes. The trial selection, extracted features and model results reported here are part of my analysis.

The repository has no general software licence. The dataset and external software dependencies retain their own terms.
