"""
Phase 5 — Step 3
Verify trial-relative EEG ↔ HR ↔ R-peak timing alignment
on a small deterministic representative set.

This corrected version:
- reads released heart-rate files as HEADERLESS numeric files,
- uses the frozen cohorts from feature_config.json,
- checks first and last frozen participant in each experiment,
- checks all discovered sessions,
- checks first and last trial in each selected session,
- reads derivative EEG headers only,
- reads HR row counts and R-peak timestamps,
- verifies event timing,
- computes the candidate common usable duration,
- computes the central 120-second interval,
- does NOT extract physiological features,
- does NOT compare conditions,
- does NOT train models.

Output:
    outputs/qc/alignment_check.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mne
import pandas as pd


VERIFIED = "VERIFIED FROM LOCAL FILE"
IMPLEMENTATION = "IMPLEMENTATION DECISION"
UNRESOLVED = "UNRESOLVED"


def fail(message: str) -> None:
    """Stop execution with a clear error."""
    raise RuntimeError(message)


def load_json(path: Path) -> dict:
    """Load a required JSON configuration file."""

    if not path.exists():
        fail(f"Required file missing: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except Exception as exc:
        fail(
            f"Could not read JSON:\n"
            f"{path}\n"
            f"{type(exc).__name__}: {exc}"
        )


def read_standard_tsv(path: Path) -> pd.DataFrame:
    """
    Read a TSV/TSV.GZ file that has a real header row.

    Used for events and R-peak timestamp files.
    """

    if not path.exists():
        fail(f"Required file missing: {path}")

    try:
        return pd.read_csv(
            path,
            sep="\t",
            compression="infer",
        )

    except Exception as exc:
        fail(
            f"Could not read TSV:\n"
            f"{path}\n"
            f"{type(exc).__name__}: {exc}"
        )


def read_headerless_hr(path: Path) -> pd.Series:
    """
    Read a released BBBD heart-rate file.

    Local inspection verified that the representative HR file
    contains numeric values from the first line and therefore
    has no header row.
    """

    if not path.exists():
        fail(f"Heart-rate file missing: {path}")

    try:
        df = pd.read_csv(
            path,
            sep="\t",
            compression="infer",
            header=None,
        )

    except Exception as exc:
        fail(
            f"Could not read heart-rate file:\n"
            f"{path}\n"
            f"{type(exc).__name__}: {exc}"
        )

    if df.empty:
        fail(
            f"Heart-rate file is empty:\n"
            f"{path}"
        )

    if df.shape[1] != 1:
        fail(
            f"Expected exactly one column in heart-rate file, "
            f"but found {df.shape[1]} columns:\n"
            f"{path}"
        )

    values = pd.to_numeric(
        df.iloc[:, 0],
        errors="coerce",
    )

    if values.isna().any():
        bad_count = int(values.isna().sum())

        fail(
            f"Heart-rate file contains "
            f"{bad_count} non-numeric values:\n"
            f"{path}"
        )

    values = values.astype(float)

    values.name = "heart_rate"

    return values


def find_rpeak_timestamp_column(
    df: pd.DataFrame,
) -> tuple[str, pd.Series]:
    """
    Identify the numeric R-peak timestamp column.

    The local files currently expose a 'timestamp' column,
    but the code still validates it explicitly.
    """

    if df.empty:
        fail("R-peak table is empty.")

    preferred_columns = []

    for column in df.columns:
        lowered = str(column).strip().lower()

        if (
            "timestamp" in lowered
            or lowered == "time"
            or lowered == "onset"
            or lowered == "time_s"
        ):
            preferred_columns.append(column)

    if preferred_columns:
        candidate_columns = preferred_columns
    else:
        candidate_columns = list(df.columns)

    numeric_candidates = []

    for column in candidate_columns:
        numeric = pd.to_numeric(
            df[column],
            errors="coerce",
        ).dropna()

        if len(numeric) > 0:
            numeric_candidates.append(
                (
                    str(column),
                    numeric,
                    len(numeric),
                )
            )

    if not numeric_candidates:
        fail(
            "Could not identify a numeric "
            "R-peak timestamp column."
        )

    numeric_candidates.sort(
        key=lambda item: item[2],
        reverse=True,
    )

    column_name, values, _ = (
        numeric_candidates[0]
    )

    return column_name, values


def trial_base_from_raw_eeg(
    raw_eeg_path: Path,
) -> str:
    """Return trial basename without '_eeg.bdf'."""

    suffix = "_eeg.bdf"

    if not raw_eeg_path.name.endswith(suffix):
        fail(
            f"Unexpected raw EEG filename: "
            f"{raw_eeg_path.name}"
        )

    return raw_eeg_path.name[:-len(suffix)]


def inspect_trial(
    experiment_number: str,
    experiment_root: Path,
    participant: str,
    session: str,
    raw_eeg_path: Path,
    hr_rate_hz: float,
    window_length_s: float,
) -> dict:
    """
    Inspect timing information for one representative trial.

    No EEG signal values or physiological features are computed.
    """

    base = trial_base_from_raw_eeg(
        raw_eeg_path
    )

    row = {
        "experiment": int(experiment_number),
        "participant_id": participant,
        "session": session,
        "trial_base": base,
        "evidence_label": VERIFIED,
        "qc_status": "FAIL",
        "failure_reason": "",
    }

    try:
        derivative_eeg = (
            experiment_root
            / "derivatives"
            / participant
            / session
            / "eeg"
            / f"{base}_desc-eeg.bdf"
        )

        hr_path = (
            experiment_root
            / "derivatives"
            / participant
            / session
            / "beh"
            / f"{base}_desc-heartrate.tsv.gz"
        )

        rpeak_path = (
            experiment_root
            / "derivatives"
            / participant
            / session
            / "beh"
            / f"{base}_desc-rpeak_timestamps.tsv.gz"
        )

        events_path = (
            experiment_root
            / participant
            / session
            / "eeg"
            / f"{base}_events.tsv"
        )

        row["raw_eeg_file"] = str(
            raw_eeg_path
        )

        row["derivative_eeg_file"] = str(
            derivative_eeg
        )

        row["heartrate_file"] = str(
            hr_path
        )

        row["rpeak_file"] = str(
            rpeak_path
        )

        row["events_file"] = str(
            events_path
        )

        required_files = [
            derivative_eeg,
            hr_path,
            rpeak_path,
            events_path,
        ]

        for required_file in required_files:
            if not required_file.exists():
                fail(
                    f"Required trial file missing: "
                    f"{required_file}"
                )

        # =========================================================
        # EEG TIMING
        # Read BDF metadata/header only.
        # =========================================================

        raw = mne.io.read_raw_bdf(
            derivative_eeg,
            preload=False,
            verbose="ERROR",
        )

        eeg_sfreq = float(
            raw.info["sfreq"]
        )

        eeg_n_times = int(
            raw.n_times
        )

        eeg_duration_s = (
            eeg_n_times
            / eeg_sfreq
        )

        row["eeg_sfreq_hz"] = (
            eeg_sfreq
        )

        row["eeg_n_times"] = (
            eeg_n_times
        )

        row["eeg_duration_s"] = (
            eeg_duration_s
        )

        # =========================================================
        # HEART-RATE TIMING
        # Important correction:
        # released HR files are headerless.
        # =========================================================

        hr_values = read_headerless_hr(
            hr_path
        )

        hr_rows = int(
            len(hr_values)
        )

        hr_duration_s = (
            hr_rows
            / hr_rate_hz
        )

        row["hr_column_name"] = (
            "heart_rate"
        )

        row["hr_header_status"] = (
            "headerless_numeric_file"
        )

        row["hr_row_count"] = (
            hr_rows
        )

        row["hr_timing_basis"] = (
            f"row_index_at_{hr_rate_hz:g}_Hz"
        )

        row["hr_duration_s"] = (
            hr_duration_s
        )

        row["hr_first_value"] = float(
            hr_values.iloc[0]
        )

        row["hr_last_value"] = float(
            hr_values.iloc[-1]
        )

        # =========================================================
        # R-PEAK TIMING
        # =========================================================

        rpeak_df = read_standard_tsv(
            rpeak_path
        )

        rpeak_column, rpeak_values = (
            find_rpeak_timestamp_column(
                rpeak_df
            )
        )

        rpeak_first_s = float(
            rpeak_values.min()
        )

        rpeak_last_s = float(
            rpeak_values.max()
        )

        row["rpeak_columns"] = "|".join(
            map(
                str,
                rpeak_df.columns,
            )
        )

        row[
            "rpeak_timestamp_column"
        ] = rpeak_column

        row["rpeak_count"] = int(
            len(rpeak_values)
        )

        row["rpeak_first_s"] = (
            rpeak_first_s
        )

        row["rpeak_last_s"] = (
            rpeak_last_s
        )

        # Basic timing-unit check only.
        # This is NOT RR artifact QC.

        max_continuous_duration = max(
            eeg_duration_s,
            hr_duration_s,
        )

        if (
            rpeak_last_s
            > max_continuous_duration * 2
        ):
            fail(
                "R-peak timestamps do not appear "
                "to be trial-relative seconds. "
                f"Last R-peak={rpeak_last_s:.6f}, "
                f"EEG duration={eeg_duration_s:.6f}, "
                f"HR duration={hr_duration_s:.6f}"
            )

        if rpeak_first_s < -1.0:
            fail(
                "Unexpected strongly negative "
                "R-peak timestamp: "
                f"{rpeak_first_s}"
            )

        # =========================================================
        # EVENT TIMING
        # =========================================================

        events_df = read_standard_tsv(
            events_path
        )

        row["events_columns"] = "|".join(
            map(
                str,
                events_df.columns,
            )
        )

        if "onset" not in events_df.columns:
            fail(
                "Required BIDS events column "
                f"'onset' missing from:\n"
                f"{events_path}"
            )

        event_onsets = pd.to_numeric(
            events_df["onset"],
            errors="coerce",
        ).dropna()

        if event_onsets.empty:
            fail(
                "No numeric event onset values in:\n"
                f"{events_path}"
            )

        event_onset_min_s = float(
            event_onsets.min()
        )

        event_onset_max_s = float(
            event_onsets.max()
        )

        row["event_onset_min_s"] = (
            event_onset_min_s
        )

        row["event_onset_max_s"] = (
            event_onset_max_s
        )

        # The locally observed event timeline starts at zero.
        # We retain trial-relative time zero as common start.

        common_start_s = 0.0

        # =========================================================
        # COMMON USABLE END
        # Conservative Phase 4C logic:
        # use the earliest end among EEG, HR, and released R-peaks.
        # =========================================================

        common_end_s = min(
            eeg_duration_s,
            hr_duration_s,
            rpeak_last_s,
        )

        common_duration_s = (
            common_end_s
            - common_start_s
        )

        row["common_start_s"] = (
            common_start_s
        )

        row["common_end_s"] = (
            common_end_s
        )

        row["common_duration_s"] = (
            common_duration_s
        )

        row[
            "eeg_hr_duration_difference_s"
        ] = abs(
            eeg_duration_s
            - hr_duration_s
        )

        row[
            "hr_event_end_difference_s"
        ] = abs(
            hr_duration_s
            - event_onset_max_s
        )

        row[
            "eeg_last_rpeak_difference_s"
        ] = abs(
            eeg_duration_s
            - rpeak_last_s
        )

        row[
            "hr_last_rpeak_difference_s"
        ] = abs(
            hr_duration_s
            - rpeak_last_s
        )

        # =========================================================
        # VERIFY FROZEN 120-SECOND WINDOW
        # =========================================================

        if common_duration_s < window_length_s:
            fail(
                "Common usable duration is shorter "
                f"than {window_length_s} seconds. "
                f"Observed="
                f"{common_duration_s:.6f}"
            )

        window_start_s = (
            (
                common_duration_s
                - window_length_s
            )
            / 2.0
        )

        window_end_s = (
            window_start_s
            + window_length_s
        )

        row["window_start_s"] = (
            window_start_s
        )

        row["window_end_s"] = (
            window_end_s
        )

        # =========================================================
        # EXPECTED SAMPLE COUNTS
        # =========================================================

        eeg_expected_samples = int(
            round(
                window_length_s
                * eeg_sfreq
            )
        )

        hr_expected_samples = int(
            round(
                window_length_s
                * hr_rate_hz
            )
        )

        row[
            "expected_eeg_samples_120s"
        ] = eeg_expected_samples

        row[
            "expected_hr_samples_120s"
        ] = hr_expected_samples

        # =========================================================
        # COUNT R-PEAKS INSIDE THE SAME FROZEN WINDOW
        # =========================================================

        rpeaks_in_window = rpeak_values[
            (
                rpeak_values
                >= window_start_s
            )
            & (
                rpeak_values
                < window_end_s
            )
        ]

        row[
            "rpeaks_in_120s_window"
        ] = int(
            len(rpeaks_in_window)
        )

        if len(rpeaks_in_window) < 2:
            fail(
                "Fewer than two R-peaks occur "
                "inside the candidate "
                "120-second window."
            )

        # No physiological RR plausibility thresholds
        # are applied here. Those belong to Step 4.

        row["qc_status"] = "PASS"
        row["failure_reason"] = ""

        return row

    except Exception as exc:
        row["qc_status"] = "FAIL"

        row["failure_reason"] = (
            f"{type(exc).__name__}: {exc}"
        )

        return row


def main() -> None:
    """Run representative Phase 5 timing verification."""

    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    config_path = (
        project_root
        / "config"
        / "feature_config.json"
    )

    config = load_json(
        config_path
    )

    dataset_root = Path(
        config["dataset_root"]
    )

    if not dataset_root.exists():
        fail(
            f"Dataset root not found: "
            f"{dataset_root}"
        )

    hr_rate_hz = float(
        config[
            "sampling_rates_hz"
        ][
            "heartrate_released"
        ]
    )

    window_length_s = float(
        config[
            "alignment_check"
        ][
            "window_length_s"
        ]
    )

    rows = []

    for experiment_number in [
        "2",
        "3",
    ]:
        exp_cfg = config[
            "experiments"
        ][
            experiment_number
        ]

        experiment_root = (
            dataset_root
            / exp_cfg["folder"]
        )

        frozen_participants = (
            exp_cfg[
                "frozen_participants"
            ]
        )

        if len(frozen_participants) < 2:
            fail(
                f"Experiment {experiment_number} "
                "does not contain enough "
                "frozen participants."
            )

        selected_participants = [
            frozen_participants[0],
            frozen_participants[-1],
        ]

        for participant in selected_participants:
            participant_root = (
                experiment_root
                / participant
            )

            if not participant_root.exists():
                fail(
                    "Frozen participant directory "
                    f"missing: {participant_root}"
                )

            session_dirs = sorted(
                [
                    path
                    for path
                    in participant_root.glob(
                        "ses-*"
                    )
                    if path.is_dir()
                ],
                key=lambda path: path.name,
            )

            if not session_dirs:
                fail(
                    f"No sessions found for "
                    f"{participant}"
                )

            for session_dir in session_dirs:
                session = session_dir.name

                eeg_dir = (
                    session_dir
                    / "eeg"
                )

                raw_eeg_files = sorted(
                    eeg_dir.glob(
                        "*_eeg.bdf"
                    ),
                    key=lambda path: path.name,
                )

                if not raw_eeg_files:
                    fail(
                        "No raw EEG BDF files "
                        f"found in {eeg_dir}"
                    )

                if len(raw_eeg_files) == 1:
                    selected_trials = [
                        raw_eeg_files[0]
                    ]

                else:
                    selected_trials = [
                        raw_eeg_files[0],
                        raw_eeg_files[-1],
                    ]

                for raw_eeg_path in selected_trials:
                    result = inspect_trial(
                        experiment_number=(
                            experiment_number
                        ),
                        experiment_root=(
                            experiment_root
                        ),
                        participant=participant,
                        session=session,
                        raw_eeg_path=(
                            raw_eeg_path
                        ),
                        hr_rate_hz=(
                            hr_rate_hz
                        ),
                        window_length_s=(
                            window_length_s
                        ),
                    )

                    rows.append(
                        result
                    )

    df = pd.DataFrame(
        rows
    )

    output_path = (
        project_root
        / "outputs"
        / "qc"
        / "alignment_check.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_path,
        index=False,
    )

    print("=" * 78)
    print("PHASE 5 — CORRECTED ALIGNMENT CHECK")
    print("=" * 78)

    print(
        f"Trials checked: "
        f"{len(df)}"
    )

    pass_count = int(
        (
            df["qc_status"]
            == "PASS"
        ).sum()
    )

    fail_count = int(
        (
            df["qc_status"]
            == "FAIL"
        ).sum()
    )

    print(
        f"[{VERIFIED}] PASS: "
        f"{pass_count}"
    )

    print(
        f"[{VERIFIED}] FAIL: "
        f"{fail_count}"
    )

    print()

    display_columns = [
        "experiment",
        "participant_id",
        "session",
        "trial_base",
        "eeg_duration_s",
        "hr_duration_s",
        "event_onset_max_s",
        "rpeak_last_s",
        "common_duration_s",
        "window_start_s",
        "window_end_s",
        "rpeaks_in_120s_window",
        "qc_status",
    ]

    available_columns = [
        column
        for column in display_columns
        if column in df.columns
    ]

    print(
        df[
            available_columns
        ].to_string(
            index=False
        )
    )

    print()
    print("TIMING DIFFERENCE SUMMARY")

    summary_columns = [
        "eeg_hr_duration_difference_s",
        "hr_event_end_difference_s",
        "eeg_last_rpeak_difference_s",
        "hr_last_rpeak_difference_s",
    ]

    for column in summary_columns:
        if column in df.columns:
            print(
                f"{column}: "
                f"min="
                f"{df[column].min():.6f}, "
                f"max="
                f"{df[column].max():.6f}"
            )

    if fail_count > 0:
        print()
        print("FAILED TRIALS:")

        failed_df = df[
            df["qc_status"]
            == "FAIL"
        ]

        for _, failed_row in (
            failed_df.iterrows()
        ):
            print(
                f"- Exp "
                f"{failed_row['experiment']} "
                f"{failed_row['participant_id']} "
                f"{failed_row['session']} "
                f"{failed_row['trial_base']}: "
                f"{failed_row['failure_reason']}"
            )

    print()
    print(
        f"Saved: {output_path}"
    )

    print()

    print(
        "No EEG spectral features, "
        "HRV features, condition comparisons, "
        "or model performance were computed."
    )

    if fail_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()

    except Exception as exc:
        print(
            "\nPHASE 5 ALIGNMENT CHECK FAILED\n"
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)