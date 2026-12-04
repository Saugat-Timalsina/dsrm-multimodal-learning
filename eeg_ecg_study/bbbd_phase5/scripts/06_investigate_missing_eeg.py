"""
Phase 5 — Missing derivative EEG investigation

Target:
Experiment 3 / sub-17 / ses-02 / stim02

Purpose:
- verify the target raw EEG exists and is readable,
- verify the expected derivative EEG is genuinely absent,
- search the Experiment 3 tree for alternate/misnamed copies,
- inspect neighboring raw and derivative EEG metadata,
- compare file structure without computing physiological features,
- produce an auditable JSON + CSV record.

NO EEG spectral features are calculated.
NO condition comparisons are performed.
NO model performance is inspected.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mne
import pandas as pd


TARGET_PARTICIPANT = "sub-17"
TARGET_SESSION = "ses-02"
TARGET_STIMULUS = "stim02"


def bdf_metadata(path: Path) -> dict:
    """
    Read BDF header/metadata only.
    Does not preload EEG samples.
    """

    result = {
        "path": str(path),
        "exists": path.exists(),
    }

    if not path.exists():
        return result

    try:
        raw = mne.io.read_raw_bdf(
            path,
            preload=False,
            verbose="ERROR",
        )

        result.update(
            {
                "readable": True,
                "file_size_bytes": path.stat().st_size,
                "sfreq_hz": float(raw.info["sfreq"]),
                "n_channels": int(len(raw.ch_names)),
                "n_times": int(raw.n_times),
                "duration_s": float(
                    raw.n_times / raw.info["sfreq"]
                ),
                "highpass_hz": float(raw.info["highpass"]),
                "lowpass_hz": float(raw.info["lowpass"]),
                "channel_names": list(raw.ch_names),
            }
        )

    except Exception as exc:
        result.update(
            {
                "readable": False,
                "error": (
                    f"{type(exc).__name__}: {exc}"
                ),
            }
        )

    return result


def main() -> None:
    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    experiment_root = Path(
        r"../data/experiment3"
    )

    if not experiment_root.exists():
        raise RuntimeError(
            f"Experiment 3 root missing: "
            f"{experiment_root}"
        )

    base = (
        f"{TARGET_PARTICIPANT}_"
        f"{TARGET_SESSION}_"
        f"task-{TARGET_STIMULUS}"
    )

    raw_path = (
        experiment_root
        / TARGET_PARTICIPANT
        / TARGET_SESSION
        / "eeg"
        / f"{base}_eeg.bdf"
    )

    expected_derivative_path = (
        experiment_root
        / "derivatives"
        / TARGET_PARTICIPANT
        / TARGET_SESSION
        / "eeg"
        / f"{base}_desc-eeg.bdf"
    )

    channels_path = (
        experiment_root
        / TARGET_PARTICIPANT
        / TARGET_SESSION
        / "eeg"
        / f"{base}_channels.tsv"
    )

    events_path = (
        experiment_root
        / TARGET_PARTICIPANT
        / TARGET_SESSION
        / "eeg"
        / f"{base}_events.tsv"
    )

    eeg_json_path = (
        experiment_root
        / TARGET_PARTICIPANT
        / TARGET_SESSION
        / "eeg"
        / f"{base}_eeg.json"
    )

    report = {
        "phase": (
            "Phase 5 — Local Data Pipeline "
            "Implementation"
        ),
        "step": (
            "Missing derivative EEG investigation"
        ),
        "target": {
            "experiment": 3,
            "participant": TARGET_PARTICIPANT,
            "session": TARGET_SESSION,
            "stimulus": TARGET_STIMULUS,
        },
        "evidence_label": (
            "VERIFIED FROM LOCAL FILE"
        ),
        "important_note": (
            "No EEG spectral features, "
            "condition comparisons, or model "
            "performance were computed."
        ),
    }

    # =========================================================
    # 1. TARGET FILE EXISTENCE
    # =========================================================

    report["target_files"] = {
        "raw_eeg": str(raw_path),
        "raw_eeg_exists": raw_path.exists(),
        "expected_derivative_eeg": str(
            expected_derivative_path
        ),
        "expected_derivative_exists": (
            expected_derivative_path.exists()
        ),
        "channels_tsv": str(channels_path),
        "channels_tsv_exists": (
            channels_path.exists()
        ),
        "events_tsv": str(events_path),
        "events_tsv_exists": (
            events_path.exists()
        ),
        "eeg_json": str(eeg_json_path),
        "eeg_json_exists": (
            eeg_json_path.exists()
        ),
    }

    # =========================================================
    # 2. TARGET RAW EEG METADATA
    # =========================================================

    report["target_raw_metadata"] = (
        bdf_metadata(raw_path)
    )

    # =========================================================
    # 3. SEARCH FOR POSSIBLE ALTERNATE / MISNAMED FILES
    # =========================================================

    alternate_matches = []

    patterns = [
        f"*{TARGET_PARTICIPANT}*"
        f"{TARGET_SESSION}*"
        f"{TARGET_STIMULUS}*",

        f"*{TARGET_PARTICIPANT}*"
        f"{TARGET_STIMULUS}*desc-eeg*",

        f"*{TARGET_PARTICIPANT}*"
        f"{TARGET_SESSION}*desc-eeg*",
    ]

    seen = set()

    for pattern in patterns:
        for path in experiment_root.rglob(
            pattern
        ):
            resolved = str(
                path.resolve()
            )

            if resolved in seen:
                continue

            seen.add(resolved)

            alternate_matches.append(
                {
                    "path": str(path),
                    "name": path.name,
                    "is_file": path.is_file(),
                    "size_bytes": (
                        path.stat().st_size
                        if path.is_file()
                        else None
                    ),
                }
            )

    report[
        "alternate_or_related_matches"
    ] = alternate_matches

    # =========================================================
    # 4. ALL DERIVATIVE EEG FILES FOR SUB-17
    # =========================================================

    subject_derivative_root = (
        experiment_root
        / "derivatives"
        / TARGET_PARTICIPANT
    )

    derivative_files = sorted(
        subject_derivative_root.rglob(
            "*_desc-eeg.bdf"
        )
    )

    derivative_rows = []

    for path in derivative_files:
        metadata = bdf_metadata(
            path
        )

        derivative_rows.append(
            {
                "filename": path.name,
                "session": (
                    path.parent.parent.name
                    if path.parent.parent
                    else ""
                ),
                "path": str(path),
                "exists": True,
                "readable": metadata.get(
                    "readable"
                ),
                "file_size_bytes": (
                    metadata.get(
                        "file_size_bytes"
                    )
                ),
                "sfreq_hz": metadata.get(
                    "sfreq_hz"
                ),
                "n_channels": metadata.get(
                    "n_channels"
                ),
                "n_times": metadata.get(
                    "n_times"
                ),
                "duration_s": metadata.get(
                    "duration_s"
                ),
                "highpass_hz": metadata.get(
                    "highpass_hz"
                ),
                "lowpass_hz": metadata.get(
                    "lowpass_hz"
                ),
            }
        )

    report[
        "sub17_derivative_eeg_count"
    ] = len(derivative_files)

    report[
        "sub17_derivative_eeg_files"
    ] = derivative_rows

    # =========================================================
    # 5. TARGET SESSION RAW EEG INVENTORY
    # =========================================================

    target_raw_dir = (
        experiment_root
        / TARGET_PARTICIPANT
        / TARGET_SESSION
        / "eeg"
    )

    target_derivative_dir = (
        experiment_root
        / "derivatives"
        / TARGET_PARTICIPANT
        / TARGET_SESSION
        / "eeg"
    )

    raw_session_files = sorted(
        target_raw_dir.glob(
            "*_eeg.bdf"
        )
    )

    derivative_session_files = sorted(
        target_derivative_dir.glob(
            "*_desc-eeg.bdf"
        )
    )

    report[
        "target_session_raw_bdf_names"
    ] = [
        path.name
        for path in raw_session_files
    ]

    report[
        "target_session_derivative_bdf_names"
    ] = [
        path.name
        for path in derivative_session_files
    ]

    # =========================================================
    # 6. COMPARE STIM01, STIM02, STIM03 AROUND TARGET
    # =========================================================

    comparison_rows = []

    for stimulus_number in [
        1,
        2,
        3,
    ]:
        stimulus = (
            f"stim{stimulus_number:02d}"
        )

        trial_base = (
            f"{TARGET_PARTICIPANT}_"
            f"{TARGET_SESSION}_"
            f"task-{stimulus}"
        )

        comparison_raw = (
            experiment_root
            / TARGET_PARTICIPANT
            / TARGET_SESSION
            / "eeg"
            / f"{trial_base}_eeg.bdf"
        )

        comparison_derivative = (
            experiment_root
            / "derivatives"
            / TARGET_PARTICIPANT
            / TARGET_SESSION
            / "eeg"
            / f"{trial_base}_desc-eeg.bdf"
        )

        raw_meta = bdf_metadata(
            comparison_raw
        )

        derivative_meta = bdf_metadata(
            comparison_derivative
        )

        comparison_rows.append(
            {
                "stimulus": stimulus,
                "raw_exists": (
                    comparison_raw.exists()
                ),
                "raw_readable": (
                    raw_meta.get(
                        "readable"
                    )
                ),
                "raw_size_bytes": (
                    raw_meta.get(
                        "file_size_bytes"
                    )
                ),
                "raw_sfreq_hz": (
                    raw_meta.get(
                        "sfreq_hz"
                    )
                ),
                "raw_n_channels": (
                    raw_meta.get(
                        "n_channels"
                    )
                ),
                "raw_duration_s": (
                    raw_meta.get(
                        "duration_s"
                    )
                ),
                "raw_highpass_hz": (
                    raw_meta.get(
                        "highpass_hz"
                    )
                ),
                "raw_lowpass_hz": (
                    raw_meta.get(
                        "lowpass_hz"
                    )
                ),
                "derivative_exists": (
                    comparison_derivative.exists()
                ),
                "derivative_readable": (
                    derivative_meta.get(
                        "readable"
                    )
                ),
                "derivative_size_bytes": (
                    derivative_meta.get(
                        "file_size_bytes"
                    )
                ),
                "derivative_sfreq_hz": (
                    derivative_meta.get(
                        "sfreq_hz"
                    )
                ),
                "derivative_n_channels": (
                    derivative_meta.get(
                        "n_channels"
                    )
                ),
                "derivative_duration_s": (
                    derivative_meta.get(
                        "duration_s"
                    )
                ),
                "derivative_highpass_hz": (
                    derivative_meta.get(
                        "highpass_hz"
                    )
                ),
                "derivative_lowpass_hz": (
                    derivative_meta.get(
                        "lowpass_hz"
                    )
                ),
            }
        )

    # =========================================================
    # 7. SAME STIMULUS IN SES-01
    # =========================================================

    reference_base = (
        f"{TARGET_PARTICIPANT}_"
        f"ses-01_"
        f"task-{TARGET_STIMULUS}"
    )

    reference_raw = (
        experiment_root
        / TARGET_PARTICIPANT
        / "ses-01"
        / "eeg"
        / f"{reference_base}_eeg.bdf"
    )

    reference_derivative = (
        experiment_root
        / "derivatives"
        / TARGET_PARTICIPANT
        / "ses-01"
        / "eeg"
        / f"{reference_base}_desc-eeg.bdf"
    )

    report[
        "same_stimulus_ses01_reference"
    ] = {
        "raw": bdf_metadata(
            reference_raw
        ),
        "derivative": bdf_metadata(
            reference_derivative
        ),
    }

    # =========================================================
    # 8. CHANNEL FILE CHECK
    # =========================================================

    if channels_path.exists():
        channels_df = pd.read_csv(
            channels_path,
            sep="\t",
        )

        report[
            "target_channels_tsv"
        ] = {
            "columns": list(
                channels_df.columns
            ),
            "row_count": int(
                len(channels_df)
            ),
            "channel_names": (
                channels_df["name"]
                .astype(str)
                .tolist()
                if "name"
                in channels_df.columns
                else []
            ),
        }

    # =========================================================
    # OUTPUT
    # =========================================================

    output_dir = (
        project_root
        / "outputs"
        / "qc"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_output = (
        output_dir
        / "missing_eeg_investigation.json"
    )

    csv_output = (
        output_dir
        / "missing_eeg_neighbor_comparison.csv"
    )

    with json_output.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    comparison_df = pd.DataFrame(
        comparison_rows
    )

    comparison_df.to_csv(
        csv_output,
        index=False,
    )

    # =========================================================
    # TERMINAL SUMMARY
    # =========================================================

    print("=" * 78)
    print(
        "PHASE 5 — MISSING DERIVATIVE "
        "EEG INVESTIGATION"
    )
    print("=" * 78)

    print(
        f"Target: Experiment 3 | "
        f"{TARGET_PARTICIPANT} | "
        f"{TARGET_SESSION} | "
        f"{TARGET_STIMULUS}"
    )

    print()

    print(
        "Raw EEG exists:",
        raw_path.exists(),
    )

    print(
        "Expected derivative EEG exists:",
        expected_derivative_path.exists(),
    )

    target_meta = report[
        "target_raw_metadata"
    ]

    print(
        "Raw EEG readable:",
        target_meta.get(
            "readable"
        ),
    )

    print(
        "Raw EEG sampling rate:",
        target_meta.get(
            "sfreq_hz"
        ),
    )

    print(
        "Raw EEG channels:",
        target_meta.get(
            "n_channels"
        ),
    )

    print(
        "Raw EEG duration:",
        target_meta.get(
            "duration_s"
        ),
    )

    print()

    print(
        "Sub-17 derivative EEG files found:",
        len(derivative_files),
    )

    print(
        "Target-session raw BDF files:",
        len(raw_session_files),
    )

    print(
        "Target-session derivative BDF files:",
        len(derivative_session_files),
    )

    print()

    print(
        "STIM01–STIM03 COMPARISON"
    )

    print(
        comparison_df.to_string(
            index=False
        )
    )

    print()

    print(
        "Possible alternate/related "
        f"matches found: "
        f"{len(alternate_matches)}"
    )

    print()

    for item in alternate_matches:
        print(
            " ",
            item["path"],
        )

    print()

    print(
        f"JSON: {json_output}"
    )

    print(
        f"CSV: {csv_output}"
    )

    print()

    print(
        "No EEG spectral features, "
        "condition comparisons, or model "
        "performance were computed."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as exc:
        print(
            "\nINVESTIGATION FAILED\n"
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)