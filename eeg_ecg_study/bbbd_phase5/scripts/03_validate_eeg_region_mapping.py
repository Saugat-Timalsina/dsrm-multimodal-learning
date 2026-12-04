"""
Phase 5 — Step 2B
Validate the frozen EEG channel-to-region mapping.

Checks:
- every verified EEG channel appears exactly once,
- no mapped channel is absent from the BBBD channel list,
- no verified BBBD EEG channel is omitted,
- Experiment 2 and Experiment 3 verified label sets agree,
- expected total is 64 channels.

No EEG signal values are loaded.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


VERIFIED = "VERIFIED FROM LOCAL FILE"
IMPLEMENTATION = "IMPLEMENTATION DECISION"


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_json(path: Path) -> dict:

    if not path.exists():
        fail(f"Required file missing: {path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    except Exception as exc:
        fail(
            f"Could not read JSON file:\n"
            f"{path}\n"
            f"{type(exc).__name__}: {exc}"
        )


def main() -> None:

    project_root = Path(__file__).resolve().parents[1]

    verification_path = (
        project_root
        / "outputs"
        / "intermediate"
        / "eeg_channel_verification.json"
    )

    mapping_path = (
        project_root
        / "config"
        / "eeg_channel_region_mapping.json"
    )

    verification = load_json(verification_path)
    mapping = load_json(mapping_path)

    experiments = verification["experiments"]

    if len(experiments) != 2:
        fail(
            "Expected exactly two experiment verification records."
        )

    exp2_labels = experiments[0][
        "channel_label_sequences"
    ][0]["labels"]

    exp3_labels = experiments[1][
        "channel_label_sequences"
    ][0]["labels"]

    if exp2_labels != exp3_labels:
        fail(
            "Experiment 2 and Experiment 3 EEG "
            "channel sequences do not match."
        )

    verified_labels = exp2_labels

    if len(verified_labels) != 64:
        fail(
            f"Expected 64 verified channels, "
            f"found {len(verified_labels)}."
        )

    regions = mapping["regions"]

    required_regions = {
        "frontal",
        "central",
        "parietal",
        "occipital",
    }

    if set(regions.keys()) != required_regions:
        fail(
            "Mapping regions do not exactly match "
            "frontal, central, parietal, occipital."
        )

    mapped_labels = []

    for region in [
        "frontal",
        "central",
        "parietal",
        "occipital",
    ]:

        labels = regions[region]

        if not labels:
            fail(
                f"Region '{region}' contains no channels."
            )

        mapped_labels.extend(labels)

    counts = Counter(mapped_labels)

    duplicates = sorted(
        [
            label
            for label, count in counts.items()
            if count > 1
        ]
    )

    if duplicates:
        fail(
            "Channels mapped more than once:\n"
            + ", ".join(duplicates)
        )

    missing = sorted(
        set(verified_labels)
        - set(mapped_labels)
    )

    extra = sorted(
        set(mapped_labels)
        - set(verified_labels)
    )

    if missing:
        fail(
            "Verified channels missing from mapping:\n"
            + ", ".join(missing)
        )

    if extra:
        fail(
            "Mapping contains channels not present "
            "in verified BBBD labels:\n"
            + ", ".join(extra)
        )

    if len(mapped_labels) != 64:
        fail(
            f"Expected 64 mapped labels, "
            f"found {len(mapped_labels)}."
        )

    print("=" * 78)
    print("EEG CHANNEL-TO-REGION MAPPING VALIDATED")
    print("=" * 78)

    print(
        f"[{VERIFIED}] "
        "Experiment 2 and Experiment 3 "
        "share the same 64-channel EEG set."
    )

    print(
        f"[{IMPLEMENTATION}] "
        "Every verified channel is assigned "
        "to exactly one region."
    )

    for region in [
        "frontal",
        "central",
        "parietal",
        "occipital",
    ]:

        print(
            f"{region}: "
            f"{len(regions[region])} channels"
        )

    print("total: 64 channels")

    print()
    print(
        "No EEG signal values, condition differences, "
        "features, or model performance were inspected."
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            "\nEEG MAPPING VALIDATION FAILED\n"
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)