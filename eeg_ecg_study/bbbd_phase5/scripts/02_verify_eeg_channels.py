"""
Phase 5 — Step 2A
Verify actual EEG channel labels before freezing regional mapping.

This script:
- reads channels.tsv files from frozen participants,
- checks whether EEG channel labels are consistent across trials,
- reads representative BDF headers without loading signal data,
- compares BDF channel labels with channels.tsv,
- does NOT assign scalp regions yet,
- does NOT extract features,
- does NOT inspect condition differences.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import mne
import pandas as pd


VERIFIED = "VERIFIED FROM LOCAL FILE"
UNRESOLVED = "UNRESOLVED"
IMPLEMENTATION = "IMPLEMENTATION DECISION"


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_config(project_root: Path) -> dict:

    path = project_root / "config" / "feature_config.json"

    if not path.exists():
        fail(f"Missing required config file: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except Exception as exc:
        fail(
            f"Could not read feature_config.json\n"
            f"{type(exc).__name__}: {exc}"
        )


def find_channel_files(
    experiment_root: Path,
    frozen_participants: list[str],
) -> list[Path]:

    files = []

    for participant in frozen_participants:

        participant_root = experiment_root / participant

        if not participant_root.exists():
            fail(
                f"Frozen participant directory missing: "
                f"{participant_root}"
            )

        participant_files = sorted(
            participant_root.glob(
                "ses-*/eeg/*_channels.tsv"
            )
        )

        if not participant_files:
            fail(
                f"No channels.tsv files found for "
                f"frozen participant {participant}"
            )

        files.extend(participant_files)

    return sorted(files)


def read_channel_file(path: Path) -> pd.DataFrame:

    try:
        df = pd.read_csv(
            path,
            sep="\t",
            dtype=str,
        )

    except Exception as exc:
        fail(
            f"Could not read channel file:\n"
            f"{path}\n"
            f"{type(exc).__name__}: {exc}"
        )

    if "name" not in df.columns:
        fail(
            f"Required column 'name' missing from:\n"
            f"{path}\n"
            f"Columns found: {list(df.columns)}"
        )

    if df["name"].isna().any():
        fail(
            f"Missing channel names in:\n{path}"
        )

    return df


def eeg_names_from_channels_tsv(
    df: pd.DataFrame,
) -> list[str]:

    # Prefer BIDS type information when available.
    if "type" in df.columns:

        types = (
            df["type"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        eeg_rows = df.loc[types == "EEG"]

        if len(eeg_rows) > 0:
            return (
                eeg_rows["name"]
                .astype(str)
                .str.strip()
                .tolist()
            )

    # If type information cannot identify EEG rows,
    # keep all labels for inspection rather than silently guessing.
    return (
        df["name"]
        .astype(str)
        .str.strip()
        .tolist()
    )


def inspect_experiment(
    experiment: str,
    experiment_root: Path,
    frozen_participants: list[str],
) -> dict:

    channel_files = find_channel_files(
        experiment_root,
        frozen_participants,
    )

    label_sequences = Counter()

    first_path_for_sequence = {}

    channel_columns_seen = Counter()

    type_values_seen = Counter()

    file_records = []

    for path in channel_files:

        df = read_channel_file(path)

        channel_columns_seen.update(
            [tuple(df.columns)]
        )

        if "type" in df.columns:
            type_values_seen.update(
                df["type"]
                .astype(str)
                .str.strip()
                .str.upper()
                .tolist()
            )

        eeg_names = eeg_names_from_channels_tsv(df)

        sequence = tuple(eeg_names)

        label_sequences[sequence] += 1

        first_path_for_sequence.setdefault(
            sequence,
            path,
        )

        file_records.append(
            {
                "path": str(path),
                "n_rows": len(df),
                "n_eeg_labels": len(eeg_names),
                "eeg_labels": eeg_names,
            }
        )

    sequence_summary = []

    for sequence, count in (
        label_sequences.most_common()
    ):

        sequence_summary.append(
            {
                "count": count,
                "n_labels": len(sequence),
                "labels": list(sequence),
                "example_file": str(
                    first_path_for_sequence[sequence]
                ),
            }
        )

    # Representative raw BDF corresponding to the
    # first verified channels.tsv file.
    representative_channels = channel_files[0]

    raw_bdf = Path(
        str(representative_channels).replace(
            "_channels.tsv",
            "_eeg.bdf",
        )
    )

    if not raw_bdf.exists():
        fail(
            "Could not find corresponding raw EEG BDF for "
            "representative channels file:\n"
            f"{raw_bdf}"
        )

    try:
        raw = mne.io.read_raw_bdf(
            raw_bdf,
            preload=False,
            verbose="ERROR",
        )

    except Exception as exc:
        fail(
            f"MNE could not read BDF header:\n"
            f"{raw_bdf}\n"
            f"{type(exc).__name__}: {exc}"
        )

    bdf_labels = list(raw.ch_names)

    bdf_sfreq = float(raw.info["sfreq"])

    # Compare against complete channels.tsv names,
    # not just EEG-type rows, because BDF may contain
    # auxiliary/status channels.
    representative_df = read_channel_file(
        representative_channels
    )

    tsv_all_labels = (
        representative_df["name"]
        .astype(str)
        .str.strip()
        .tolist()
    )

    overlap = [
        name
        for name in tsv_all_labels
        if name in bdf_labels
    ]

    return {
        "experiment": experiment,
        "evidence_label": VERIFIED,
        "experiment_root": str(experiment_root),
        "frozen_participant_count": len(
            frozen_participants
        ),
        "channels_tsv_files_inspected": len(
            channel_files
        ),
        "unique_channel_label_sequences": len(
            label_sequences
        ),
        "channel_label_sequences": sequence_summary,
        "channels_tsv_column_patterns": [
            {
                "columns": list(columns),
                "file_count": count,
            }
            for columns, count
            in channel_columns_seen.items()
        ],
        "channel_type_values": dict(
            sorted(type_values_seen.items())
        ),
        "representative_channels_tsv": str(
            representative_channels
        ),
        "representative_raw_bdf": str(raw_bdf),
        "representative_bdf_sfreq_hz": bdf_sfreq,
        "representative_bdf_channel_count": len(
            bdf_labels
        ),
        "representative_bdf_channel_labels": (
            bdf_labels
        ),
        "representative_tsv_all_labels": (
            tsv_all_labels
        ),
        "representative_tsv_bdf_label_overlap": (
            overlap
        ),
        "region_mapping_status": UNRESOLVED,
    }


def main() -> None:

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(project_root)

    dataset_root = Path(
        config["dataset_root"]
    )

    if not dataset_root.exists():
        fail(
            f"Configured dataset root does not exist:\n"
            f"{dataset_root}"
        )

    results = []

    for experiment_number in ["2", "3"]:

        exp_config = config["experiments"][
            experiment_number
        ]

        experiment_root = (
            dataset_root / exp_config["folder"]
        )

        result = inspect_experiment(
            experiment=f"Experiment {experiment_number}",
            experiment_root=experiment_root,
            frozen_participants=(
                exp_config["frozen_participants"]
            ),
        )

        results.append(result)

    output = {
        "phase": (
            "Phase 5 — Local Data Pipeline "
            "Implementation"
        ),
        "step": (
            "2A — Verify EEG channel labels"
        ),
        "implementation_label": IMPLEMENTATION,
        "important_note": (
            "No scalp-region mapping has been assigned "
            "yet. This output exists so the mapping can "
            "be frozen only after actual local EEG labels "
            "have been reviewed."
        ),
        "experiments": results,
    }

    output_path = (
        project_root
        / "outputs"
        / "intermediate"
        / "eeg_channel_verification.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
        )

    print("=" * 78)
    print("PHASE 5 — EEG CHANNEL VERIFICATION")
    print("=" * 78)

    for result in results:

        print()
        print(result["experiment"])

        print(
            f"[{VERIFIED}] channels.tsv files inspected: "
            f"{result['channels_tsv_files_inspected']}"
        )

        print(
            f"[{VERIFIED}] unique EEG label sequences: "
            f"{result['unique_channel_label_sequences']}"
        )

        for i, seq in enumerate(
            result["channel_label_sequences"],
            start=1,
        ):

            print()
            print(
                f"  Sequence {i}: "
                f"{seq['count']} files"
            )

            print(
                f"  Number of labels: "
                f"{seq['n_labels']}"
            )

            print(
                "  Labels:"
            )

            print(
                "  "
                + ", ".join(seq["labels"])
            )

        print()
        print(
            f"[{VERIFIED}] Representative raw BDF:"
        )

        print(
            f"  {result['representative_raw_bdf']}"
        )

        print(
            f"[{VERIFIED}] BDF sampling frequency: "
            f"{result['representative_bdf_sfreq_hz']} Hz"
        )

        print(
            f"[{VERIFIED}] BDF channel count: "
            f"{result['representative_bdf_channel_count']}"
        )

        print(
            f"[{VERIFIED}] BDF labels:"
        )

        print(
            "  "
            + ", ".join(
                result[
                    "representative_bdf_channel_labels"
                ]
            )
        )

    print()
    print("=" * 78)

    print(
        f"[{UNRESOLVED}] "
        "EEG channel-to-region mapping has NOT "
        "been assigned yet."
    )

    print(
        "No EEG signal values or model performance "
        "were inspected."
    )

    print()
    print(
        f"Saved: {output_path}"
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            "\nPHASE 5 EEG CHANNEL VERIFICATION FAILED\n"
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)