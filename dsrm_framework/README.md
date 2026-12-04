# Offline Contracts v0.3

The November 28 project review accepted a bounded offline implementation. This distribution contains the [runtime](offline_contracts/), [schemas and policy](spec/), [architecture crosswalk](architecture/), [invented example](examples/) and [release tests](tests/). It has no live acquisition, learner diagnosis, intervention engine or demonstrated educational effect. Independent transfer evaluation remains incomplete.

Run from this directory using standard-library Python 3.11 or later.

```sh
python3 -B -m examples.demo
python3 -B -m unittest discover -s tests -v
```

The example requests right before left. The returned means are 9 and 4 in that order. The bundle carries block hashes, window, source references, configuration lineage and boundaries. Missing required evidence can produce abstention. Malformed input can produce rejection. No automatic fallback selects a different modality.

**Distribution boundary.** The original evidence runner combines evaluation and reporting. It and its assessment inputs are excluded. The package retains the actual validation, archive adapter, timing, feature and assembly logic. A release-specific registry points only to [invented assumptions](examples/assumptions.json). The corresponding integrity manifest and its pinned digest in `contracts.py` differ from the accepted package. Hash checking remains active. These tests exercise the distributed subset. They cannot certify the original acceptance suite, independent transfer or physiological validity.

The archive adapter preserves historical availability labels from its original context. Some upstream records are now available separately in this release. See the [updated ledger](../reproducibility/known_limitations.md).
