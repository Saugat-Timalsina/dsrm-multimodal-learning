# Offline Contracts v0.3

I developed this part of the framework to handle a practical problem. Two streams can contain valid numbers and still refer to different trials or different time intervals. Before combining them, the software checks their identity, timing, validity and permitted use.

A **contract** is a rule about the information a record must contain and what the software may do with it. **Offline** means the code works with existing records or synthetic examples. It does not collect live signals or deliver an intervention.

## What changed in version 0.3?

The version number belongs to this software. The package reports `0.3.0`, abbreviated here to **v0.3**. The [EEG and cardiac feature tables](../eeg_ecg_study/protocols/) use a separate V1/V2 numbering scheme.

| Software version | Change |
|---|---|
| v0.1 | Introduced the offline interfaces for reading records, checking timing and validity, and combining synthetic features. |
| v0.2 | Tightened checks on requests, individual records and the files used to verify integrity. |
| v0.3 | Checks the names of requested inputs before deciding whether the inputs are available. A malformed name leads to rejection. A valid request with missing data can lead to abstention. |

Individual files also have revision numbers. For example, `schemas_v2.json` defines record formats and `policy_v3.json` defines permitted operations. Both belong to the v0.3 implementation.

The November 28 project review covered the original offline implementation. Independent transfer evaluation is still pending. I have not tested the framework as a live intervention or measured its effect on learning.

[Source code](offline_contracts/) · [Schemas and policy](spec/) · [Architecture](architecture/) · [Example](examples/) · [Tests](tests/)

## Try the example

Run from this directory using standard-library Python 3.11 or later.

```sh
python3 -B -m examples.demo
python3 -B -m unittest discover -s tests -v
```

The example supplies two synthetic streams, left and right, and requests the output in the reverse order. The result is `[9, 4]`, the mean of the right stream followed by the mean of the left. The output also records the window, source references and hashes used to construct it.

If a required stream is missing, the software can abstain. If a request is malformed, it can reject it. It does not silently switch to a different set of inputs.

## Differences from the original package

I kept the original evaluation runner and assessment materials separate. The version here uses a registry for the [synthetic example](examples/assumptions.json), with a corresponding integrity manifest and an updated hash in `contracts.py`. The validation, timing, feature and assembly rules are unchanged.

The tests cover the code distributed here. They do not repeat the original assessment or establish the physiological meaning of a feature.

The archive adapter retains the availability labels recorded when it was written. The [verification notes](../reproducibility/known_limitations.md) describe records recovered since then.
