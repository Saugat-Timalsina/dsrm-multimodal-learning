# Data access, attribution and redistribution

Jens Madsen, Nikhil Kuppa and Lucas Parra, *The Brain, Body, and Behavior Dataset (BBBD): Multimodal Recordings during Educational Videos*. Obtain the [Zenodo v1.1 record](https://zenodo.org/records/22968459) and cite the [Scientific Data descriptor](https://doi.org/10.1038/s41597-026-07215-1). The record lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve attribution, identify changes and check terms on the exact files obtained. This project selected trials, summarized signals and computed new model outputs. The dataset authors do not endorse this analysis.

The recovery audit matched E2/E3 paths and sizes to that release. Earlier archives share checksums. A later record differs in member sizes. The exact historical download instance is unresolved. Record the version and hashes of any independently obtained files.

## Expected input layout

Extract E2 and E3 separately. In a disposable workspace put `data` beside `bbbd_phase5`. For each `experiment2` or `experiment3` directory retain the BIDS hierarchy. Below, BASE denotes `sub-XX_ses-YY_task-stimZZ`.

```text
sub-XX/ses-YY/eeg/BASE_eeg.bdf
derivatives/sub-XX/ses-YY/eeg/BASE_desc-eeg.bdf
derivatives/sub-XX/ses-YY/beh/BASE_desc-heartrate.tsv.gz
derivatives/sub-XX/ses-YY/beh/BASE_desc-rpeak_timestamps.tsv.gz
```

Keep associated metadata and sidecars. This layout alone cannot reconstruct missing historical adjudications.

## What may be inspected here

Only project code, specifications, documentation, aggregate results, project plots and provenance records are distributed for private review. Public BBBD study codes remain where required by the cohort configuration, validation logic or frozen exclusion note. These pseudonyms can link back to the public archive. No raw recordings, individual feature vectors, participant score tables or trial predictions are supplied. Contact the project custodian for a separate access and ethics review before any row-level sharing. No access is promised.

No third-party library, literature PDF, stimulus or outside figure is bundled. Install dependencies under their own terms. No blanket license is assigned to this repository. Confirm ownership, institutional terms, participant linkage risk and the intended software license before broader distribution.
