# Offline Contracts v0.3

I developed this part of the framework to handle a practical problem. Two streams can contain valid numbers and still refer to different trials or different time intervals. Before combining them, the software checks their identity, timing, validity and permitted use.

The November 28 project review covered this offline implementation. Independent transfer evaluation is still pending. I have not tested the framework as a live intervention or measured its effect on learning.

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
