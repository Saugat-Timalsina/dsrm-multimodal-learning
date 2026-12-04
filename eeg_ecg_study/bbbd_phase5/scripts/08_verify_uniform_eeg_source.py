"""
Phase 5 — Uniform EEG source verification

Purpose:
Verify that every frozen Experiment 2 and Experiment 3 trial has a
readable non-derivative EEG BDF with the expected basic structure.

No EEG features are calculated.
No condition comparisons are performed.
No model performance is inspected.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mne
import pandas as pd


def load_json(path: Path) -> dict:
    if not path.exists():
        raise RuntimeError(
            f"Required config missing: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def inspect_bdf(
    path: Path,
    expected_sfreq: float,
    expected_channels: int,
    minimum_duration_s: float,
) -> dict:

    row = {
        "path": str(path),
        "exists": path.exists(),
        "readable": False,
        "status": "FAIL",
        "reason": "",
    }

    if not path.exists():
        row["reason"] = "EEG FILE MISSING"
        return row

    try:
        raw = mne.io.read_raw_bdf(
            path,
            preload=False,
            verbose="ERROR",
        )

        sfreq = float(
            raw.info["sfreq"]
        )

        n_channels = int(
            len(raw.ch_names)
        )

        n_times = int(
            raw.n_times
        )

        duration_s = (
            n_times / sfreq
        )

        row.update(
            {
                "readable": True,
                "sfreq_hz": sfreq,
                "n_channels": n_channels,
                "n_times": n_times,
                "duration_s": duration_s,
                "channel_names": "|".join(
                    raw.ch_names
                ),
            }
        )

        reasons = []

        if sfreq != expected_sfreq:
            reasons.append(
                "UNEXPECTED_SAMPLING_RATE"
            )

        if n_channels != expected_channels:
            reasons.append(
                "UNEXPECTED_CHANNEL_COUNT"
            )

        if duration_s < minimum_duration_s:
            reasons.append(
                "DURATION_BELOW_120S"
            )

        if reasons:
            row["status"] = "FAIL"
            row["reason"] = "|".join(
                reasons
            )

        else:
            row["status"] = "PASS"
            row["reason"] = ""

        return row

    except Exception as exc:
        row["reason"] = (
            f"{type(exc).__name__}: {exc}"
        )

        return row


def main() -> None:

    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    config = load_json(
        project_root
        / "config"
        / "feature_config.json"
    )

    dataset_root = Path(
        config["dataset_root"]
    )

    expected_sfreq = float(
        config[
            "sampling_rates_hz"
        ][
            "eeg_released"
        ]
    )

    minimum_duration_s = float(
        config[
            "window"
        ][
            "length_s"
        ]
    )

    expected_channels = 64

    rows = []

    print("=" * 78)
    print(
        "PHASE 5 — UNIFORM EEG SOURCE VERIFICATION"
    )
    print("=" * 78)

    for experiment_number in [
        "2",
        "3",
    ]:

        experiment_config = (
            config[
                "experiments"
            ][
                experiment_number
            ]
        )

        experiment_root = (
            dataset_root
            / experiment_config[
                "folder"
            ]
        )

        participants = (
            experiment_config[
                "frozen_participants"
            ]
        )

        videos_per_condition = int(
            experiment_config[
                "expected_videos_per_condition"
            ]
        )

        for participant in participants:

            for session in [
                "ses-01",
                "ses-02",
            ]:

                for stimulus_number in range(
                    1,
                    videos_per_condition + 1,
                ):

                    stimulus = (
                        f"stim{stimulus_number:02d}"
                    )

                    base = (
                        f"{participant}_"
                        f"{session}_"
                        f"task-{stimulus}"
                    )

                    eeg_path = (
                        experiment_root
                        / participant
                        / session
                        / "eeg"
                        / f"{base}_eeg.bdf"
                    )

                    result = inspect_bdf(
                        eeg_path,
                        expected_sfreq=(
                            expected_sfreq
                        ),
                        expected_channels=(
                            expected_channels
                        ),
                        minimum_duration_s=(
                            minimum_duration_s
                        ),
                    )

                    result.update(
                        {
                            "experiment": int(
                                experiment_number
                            ),
                            "participant_id": (
                                participant
                            ),
                            "session": session,
                            "stimulus": stimulus,
                        }
                    )

                    rows.append(
                        result
                    )

    df = pd.DataFrame(
        rows
    )

    expected_total = (
        config["experiments"]["2"][
            "expected_feature_rows"
        ]
        +
        config["experiments"]["3"][
            "expected_feature_rows"
        ]
    )

    if len(df) != expected_total:
        raise RuntimeError(
            f"Expected {expected_total} rows, "
            f"generated {len(df)}."
        )

    output_dir = (
        project_root
        / "outputs"
        / "qc"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        output_dir
        / "uniform_eeg_source_check.csv"
    )

    json_path = (
        output_dir
        / "uniform_eeg_source_summary.json"
    )

    df.to_csv(
        csv_path,
        index=False,
    )

    pass_count = int(
        (
            df["status"]
            == "PASS"
        ).sum()
    )

    fail_count = int(
        (
            df["status"]
            == "FAIL"
        ).sum()
    )

    summary = {
        "phase": (
            "Phase 5 — Local Data Pipeline "
            "Implementation"
        ),
        "step": (
            "Uniform non-derivative EEG "
            "source verification"
        ),
        "expected_trials": int(
            expected_total
        ),
        "rows_generated": int(
            len(df)
        ),
        "pass": pass_count,
        "fail": fail_count,
        "expected_sampling_rate_hz": (
            expected_sfreq
        ),
        "expected_channel_count": (
            expected_channels
        ),
        "minimum_duration_s": (
            minimum_duration_s
        ),
        "important_note": (
            "No EEG spectral features, "
            "condition comparisons, or "
            "model performance were computed."
        ),
    }

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )

    print(
        f"Expected trials: {expected_total}"
    )

    print(
        f"Rows generated: {len(df)}"
    )

    print(
        f"PASS: {pass_count}"
    )

    print(
        f"FAIL: {fail_count}"
    )

    print()

    for experiment_number in [
        2,
        3,
    ]:

        subset = df[
            df["experiment"]
            == experiment_number
        ]

        print(
            f"Experiment {experiment_number}: "
            f"{int((subset['status']=='PASS').sum())} PASS / "
            f"{int((subset['status']=='FAIL').sum())} FAIL"
        )

    failed = df[
        df["status"]
        != "PASS"
    ]

    if not failed.empty:

        print()
        print("FAILED TRIALS")

        for _, row in (
            failed.iterrows()
        ):

            print(
                f"Exp {row['experiment']} | "
                f"{row['participant_id']} | "
                f"{row['session']} | "
                f"{row['stimulus']} | "
                f"{row['reason']}"
            )

    print()
    print(
        f"CSV: {csv_path}"
    )

    print(
        f"Summary: {json_path}"
    )

    print()

    print(
        "No EEG features or model "
        "performance were computed."
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            "\nUNIFORM EEG SOURCE "
            "VERIFICATION FAILED\n"
            f"{type(exc).__name__}: "
            f"{exc}",
            file=sys.stderr,
        )

        sys.exit(1)