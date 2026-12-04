"""
Phase 5 — Step 1
Local BBBD directory/file structure inspection.

This script:
- does NOT extract physiological features,
- does NOT inspect class separation,
- does NOT train models,
- does NOT modify the BBBD dataset.

Outputs:
    outputs/intermediate/local_structure_inspection.json
    outputs/intermediate/local_file_inventory.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


VERIFIED = "VERIFIED FROM LOCAL FILE"
IMPLEMENTATION = "IMPLEMENTATION DECISION"
UNRESOLVED = "UNRESOLVED"


def fail(message: str) -> None:
    raise RuntimeError(message)


def normalized_extension(path: Path) -> str:
    name = path.name.lower()

    if name.endswith(".tsv.gz"):
        return ".tsv.gz"

    if name.endswith(".csv.gz"):
        return ".csv.gz"

    return path.suffix.lower() if path.suffix else "[no extension]"


def classify_file(path: Path) -> str:
    """
    Classify files based only on their filenames.

    Finding a filename does NOT yet prove its contents are valid.
    """

    name = path.name.lower()

    if name == "participants.tsv":
        return "participants_tsv"

    if name == "dataset_description.json":
        return "dataset_description"

    if "channels" in name and name.endswith(".tsv"):
        return "channels_tsv"

    if "scans" in name and name.endswith(".tsv"):
        return "scans_tsv"

    if "_eeg" in name:
        return "eeg"

    if "_ecg" in name:
        return "ecg"

    if "heartrate" in name or "heart_rate" in name:
        return "heartrate"

    if "rpeak" in name or "r_peak" in name:
        return "rpeaks"

    if "_events" in name:
        return "events"

    return "other"


def load_participants(root: Path) -> dict:
    participants_path = root / "participants.tsv"

    if not participants_path.exists():
        fail(
            f"Required file missing: {participants_path}\n"
            "Cannot verify participant index."
        )

    try:
        df = pd.read_csv(
            participants_path,
            sep="\t",
            dtype=str,
        )

    except Exception as exc:
        fail(
            f"Could not read {participants_path}\n"
            f"{type(exc).__name__}: {exc}"
        )

    if "participant_id" not in df.columns:
        fail(
            "Required column 'participant_id' is missing from "
            f"{participants_path}\n"
            f"Columns found: {list(df.columns)}"
        )

    participant_ids = (
        df["participant_id"]
        .astype(str)
        .str.strip()
        .tolist()
    )

    if any(pid == "" for pid in participant_ids):
        fail(
            f"Blank participant_id found in {participants_path}"
        )

    duplicates = sorted(
        df.loc[
            df["participant_id"].duplicated(),
            "participant_id",
        ]
        .astype(str)
        .tolist()
    )

    if duplicates:
        fail(
            f"Duplicate participant IDs found: {duplicates}"
        )

    return {
        "evidence_label": VERIFIED,
        "path": str(participants_path.resolve()),
        "columns": list(df.columns),
        "participant_count": len(df),
        "participant_ids": participant_ids,
    }


def inspect_experiment(
    experiment_label: str,
    root: Path,
) -> tuple[dict, list[dict]]:

    if not root.exists():
        fail(
            f"{experiment_label} folder does not exist:\n"
            f"{root}"
        )

    if not root.is_dir():
        fail(
            f"{experiment_label} path is not a directory:\n"
            f"{root}"
        )

    participants = load_participants(root)

    all_files = sorted(
        [
            path
            for path in root.rglob("*")
            if path.is_file()
        ],
        key=lambda path: str(path).lower(),
    )

    if not all_files:
        fail(
            f"No files found under {root}"
        )

    all_dirs = sorted(
        [
            path
            for path in root.rglob("*")
            if path.is_dir()
        ],
        key=lambda path: str(path).lower(),
    )

    extension_counts = Counter()
    category_counts = Counter()
    category_examples = defaultdict(list)

    inventory_rows = []

    for path in all_files:

        relative_path = path.relative_to(root)

        extension = normalized_extension(path)
        category = classify_file(path)

        extension_counts[extension] += 1
        category_counts[category] += 1

        if len(category_examples[category]) < 8:
            category_examples[category].append(
                str(relative_path)
            )

        inventory_rows.append(
            {
                "experiment": experiment_label,
                "evidence_label": VERIFIED,
                "relative_path": str(relative_path),
                "filename": path.name,
                "extension": extension,
                "category": category,
                "size_bytes": path.stat().st_size,
            }
        )

    subject_dirs = sorted(
        {
            path.name
            for path in all_dirs
            if path.name.lower().startswith("sub-")
        }
    )

    session_dirs = sorted(
        {
            path.name
            for path in all_dirs
            if path.name.lower().startswith("ses-")
        }
    )

    top_level_entries = sorted(
        [
            {
                "name": path.name,
                "type": (
                    "directory"
                    if path.is_dir()
                    else "file"
                ),
            }
            for path in root.iterdir()
        ],
        key=lambda item: item["name"].lower(),
    )

    report = {
        "experiment": experiment_label,
        "evidence_label": VERIFIED,
        "root": str(root.resolve()),
        "participants_tsv": participants,
        "total_files": len(all_files),
        "total_directories": len(all_dirs),
        "subject_directory_count": len(subject_dirs),
        "subject_directory_names": subject_dirs,
        "session_directory_names": session_dirs,
        "extension_counts": dict(
            sorted(extension_counts.items())
        ),
        "recognized_file_category_counts": dict(
            sorted(category_counts.items())
        ),
        "representative_paths_by_category": {
            category: paths
            for category, paths
            in sorted(category_examples.items())
        },
        "top_level_entries": top_level_entries,
    }

    return report, inventory_rows


def print_summary(report: dict) -> None:

    print("\n" + "=" * 78)
    print(report["experiment"])
    print("=" * 78)

    print(
        f"[{report['evidence_label']}] ROOT:"
    )
    print(f"  {report['root']}")

    participants = report["participants_tsv"]

    print(
        f"\n[{participants['evidence_label']}] "
        "participants.tsv"
    )

    print(
        f"  Participant count: "
        f"{participants['participant_count']}"
    )

    print(
        f"  Columns: {participants['columns']}"
    )

    print(
        f"\n[{VERIFIED}] "
        "Subject directories discovered: "
        f"{report['subject_directory_count']}"
    )

    print(
        f"\n[{VERIFIED}] Session directories:"
    )

    if report["session_directory_names"]:
        print(
            "  "
            + ", ".join(
                report["session_directory_names"]
            )
        )
    else:
        print("  [none discovered]")

    print(
        f"\n[{VERIFIED}] "
        f"Total files: {report['total_files']}"
    )

    print("\nFile extensions:")

    for extension, count in (
        report["extension_counts"].items()
    ):
        print(f"  {extension}: {count}")

    print("\nRecognized file categories:")

    for category, count in (
        report[
            "recognized_file_category_counts"
        ].items()
    ):
        print(f"  {category}: {count}")

    print("\nRepresentative paths:")

    for category, paths in (
        report[
            "representative_paths_by_category"
        ].items()
    ):

        if category == "other":
            continue

        print(f"\n  {category}:")

        for path in paths:
            print(f"    {path}")

    print("\nTop-level entries:")

    for entry in report["top_level_entries"]:
        print(
            f"  [{entry['type']}] "
            f"{entry['name']}"
        )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Inspect BBBD Experiment 2 and Experiment 3 "
            "local filesystem structure."
        )
    )

    parser.add_argument(
        "--dataset-root",
        required=True,
        help=(
            "Parent directory containing "
            "experiment2 and experiment3."
        ),
    )

    parser.add_argument(
        "--exp2-name",
        default="experiment2",
    )

    parser.add_argument(
        "--exp3-name",
        default="experiment3",
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/intermediate",
    )

    args = parser.parse_args()

    dataset_root = Path(
        args.dataset_root
    ).expanduser()

    if not dataset_root.exists():
        fail(
            "Dataset root does not exist:\n"
            f"{dataset_root}"
        )

    exp2_root = (
        dataset_root / args.exp2_name
    )

    exp3_root = (
        dataset_root / args.exp3_name
    )

    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    exp2_report, exp2_inventory = (
        inspect_experiment(
            "Experiment 2",
            exp2_root,
        )
    )

    exp3_report, exp3_inventory = (
        inspect_experiment(
            "Experiment 3",
            exp3_root,
        )
    )

    combined_report = {
        "phase": (
            "Phase 5 — Local Data Pipeline "
            "Implementation"
        ),
        "step": (
            "1 — Local directory/file "
            "structure inspection"
        ),
        "implementation_label": IMPLEMENTATION,
        "local_evidence_label": VERIFIED,
        "important_note": (
            "This inspection verifies only files "
            "and directories observed locally. "
            "It does not certify EEG channel mapping, "
            "temporal alignment, RR validity, "
            "physiological features, or model performance."
        ),
        "experiments": [
            exp2_report,
            exp3_report,
        ],
    }

    json_path = (
        output_dir
        / "local_structure_inspection.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            combined_report,
            file,
            indent=2,
        )

    inventory_df = pd.DataFrame(
        exp2_inventory + exp3_inventory
    )

    csv_path = (
        output_dir
        / "local_file_inventory.csv"
    )

    inventory_df.to_csv(
        csv_path,
        index=False,
    )

    print_summary(exp2_report)
    print_summary(exp3_report)

    print("\n" + "=" * 78)
    print("INSPECTION COMPLETE")
    print("=" * 78)

    print(
        f"[{VERIFIED}] JSON report:"
    )
    print(f"  {json_path.resolve()}")

    print(
        f"\n[{VERIFIED}] File inventory:"
    )
    print(f"  {csv_path.resolve()}")

    print(
        "\nNo physiological features were extracted."
    )

    print(
        "No condition distributions or "
        "ML performance were inspected."
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            "\nPHASE 5 INSPECTION FAILED\n"
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)