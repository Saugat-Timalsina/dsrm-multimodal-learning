"""
Phase 5 — Step 4
Full frozen-cohort RR quality-control validation.

Expected trial grid
-------------------
Experiment 2:
    25 participants x 2 sessions x 5 videos = 250 trials

Experiment 3:
    18 participants x 2 sessions x 6 videos = 216 trials

Total:
    466 trials

Purpose
-------
Apply the PREDECLARED RR quality-control rule to every expected
trial in the frozen cohorts before ECG feature extraction.

This script does NOT:
- compare Attentive vs Distracted,
- compute final RMSSD or SDNN feature values,
- compute EEG spectral features,
- train models,
- inspect balanced accuracy or macro-F1,
- alter thresholds based on results.

Outputs
-------
outputs/qc/rr_qc_all_trials.csv
outputs/qc/rr_qc_summary.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import mne
import numpy as np
import pandas as pd


VERIFIED = "VERIFIED FROM LOCAL FILE"
IMPLEMENTATION = "IMPLEMENTATION DECISION"


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_json(path: Path) -> dict:
    if not path.exists():
        fail(f"Required JSON file missing: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except Exception as exc:
        fail(
            f"Could not read JSON:\n"
            f"{path}\n"
            f"{type(exc).__name__}: {exc}"
        )


def read_headerless_hr(path: Path) -> pd.Series:
    """
    Read released BBBD heart-rate data.

    Local inspection verified that these files are headerless
    single-column numeric files.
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
        fail(f"Heart-rate file is empty: {path}")

    if df.shape[1] != 1:
        fail(
            "Expected one heart-rate column, "
            f"found {df.shape[1]}:\n"
            f"{path}"
        )

    values = pd.to_numeric(
        df.iloc[:, 0],
        errors="coerce",
    )

    if values.isna().any():
        fail(
            f"Heart-rate file contains "
            f"{int(values.isna().sum())} "
            f"non-numeric rows:\n{path}"
        )

    values = values.astype(float)

    if not np.isfinite(values.to_numpy()).all():
        fail(
            f"Heart-rate file contains non-finite "
            f"values:\n{path}"
        )

    return values


def read_rpeak_timestamps(
    path: Path,
) -> tuple[str, np.ndarray]:
    """
    Read released R-peak timestamps and identify the
    numeric timestamp column.
    """

    if not path.exists():
        fail(f"R-peak file missing: {path}")

    try:
        df = pd.read_csv(
            path,
            sep="\t",
            compression="infer",
        )

    except Exception as exc:
        fail(
            f"Could not read R-peak file:\n"
            f"{path}\n"
            f"{type(exc).__name__}: {exc}"
        )

    if df.empty:
        fail(f"R-peak file is empty: {path}")

    preferred = []

    for column in df.columns:
        name = str(column).strip().lower()

        if (
            "timestamp" in name
            or name == "time"
            or name == "onset"
            or name == "time_s"
        ):
            preferred.append(column)

    if preferred:
        candidates = preferred
    else:
        candidates = list(df.columns)

    usable = []

    for column in candidates:
        numeric = pd.to_numeric(
            df[column],
            errors="coerce",
        ).dropna()

        if len(numeric) > 0:
            usable.append(
                (
                    str(column),
                    numeric.to_numpy(
                        dtype=float
                    ),
                    len(numeric),
                )
            )

    if not usable:
        fail(
            f"No numeric R-peak timestamp column "
            f"found in:\n{path}"
        )

    usable.sort(
        key=lambda item: item[2],
        reverse=True,
    )

    column_name, timestamps, _ = usable[0]

    if not np.isfinite(timestamps).all():
        fail(
            f"R-peak timestamps contain "
            f"non-finite values:\n{path}"
        )

    return column_name, timestamps


def inspect_trial(
    experiment_number: str,
    experiment_root: Path,
    participant: str,
    session: str,
    stimulus_number: int,
    hr_rate_hz: float,
    window_length_s: float,
    min_rr_s: float,
    max_rr_s: float,
    minimum_valid_rr_count: int,
    minimum_valid_rr_proportion: float,
) -> dict:
    """
    Apply the predeclared RR QC rule to one expected trial.
    """

    stimulus = f"stim{stimulus_number:02d}"

    base = (
        f"{participant}_"
        f"{session}_"
        f"task-{stimulus}"
    )

    raw_eeg_path = (
        experiment_root
        / participant
        / session
        / "eeg"
        / f"{base}_eeg.bdf"
    )

    derivative_eeg_path = (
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

    row = {
        "experiment": int(experiment_number),
        "participant_id": participant,
        "session": session,
        "stimulus": stimulus,
        "trial_base": base,
        "evidence_label": VERIFIED,
        "raw_eeg_exists": raw_eeg_path.exists(),
        "derivative_eeg_exists": (
            derivative_eeg_path.exists()
        ),
        "heartrate_exists": hr_path.exists(),
        "rpeak_exists": rpeak_path.exists(),
        "window_status": "NOT_EVALUATED",
        "rr_qc_status": "NOT_EVALUATED",
        "failure_reason": "",
        "non_rr_note": "",
    }

    try:
        # =====================================================
        # Required inputs for RR-window validation
        # =====================================================

        missing = []

        if not raw_eeg_path.exists():
            missing.append("raw EEG")

        if not hr_path.exists():
            missing.append("heart-rate")

        if not rpeak_path.exists():
            missing.append("R-peak")

        if missing:
            row["window_status"] = "FAIL"
            row["rr_qc_status"] = "NOT_EVALUATED"
            row["failure_reason"] = (
                "MISSING REQUIRED INPUT: "
                + ", ".join(missing)
            )
            return row

        if not derivative_eeg_path.exists():
            row["non_rr_note"] = (
                "Derivative EEG missing; "
                "does not invalidate RR QC, "
                "but must be resolved before EEG "
                "feature extraction."
            )

        # =====================================================
        # RAW EEG DURATION
        #
        # Use raw EEG here because the frozen Phase 4B/4C
        # trial grid and duration audit retained all expected
        # trials, including a known case without derivative EEG.
        # =====================================================

        raw = mne.io.read_raw_bdf(
            raw_eeg_path,
            preload=False,
            verbose="ERROR",
        )

        eeg_sfreq_hz = float(
            raw.info["sfreq"]
        )

        eeg_n_times = int(
            raw.n_times
        )

        eeg_duration_s = (
            eeg_n_times
            / eeg_sfreq_hz
        )

        row["eeg_sfreq_hz"] = eeg_sfreq_hz
        row["eeg_n_times"] = eeg_n_times
        row["eeg_duration_s"] = eeg_duration_s

        # =====================================================
        # HEART-RATE DURATION
        # =====================================================

        hr_values = read_headerless_hr(
            hr_path
        )

        hr_row_count = int(
            len(hr_values)
        )

        hr_duration_s = (
            hr_row_count
            / hr_rate_hz
        )

        row["hr_row_count"] = hr_row_count
        row["hr_duration_s"] = hr_duration_s

        # =====================================================
        # R-PEAK FILE
        # =====================================================

        (
            rpeak_column,
            rpeak_timestamps,
        ) = read_rpeak_timestamps(
            rpeak_path
        )

        row["rpeak_timestamp_column"] = (
            rpeak_column
        )

        row["total_rpeaks_file"] = int(
            len(rpeak_timestamps)
        )

        if len(rpeak_timestamps) < 2:
            row["window_status"] = "FAIL"
            row["rr_qc_status"] = "NOT_EVALUATED"
            row["failure_reason"] = (
                "FEWER THAN TWO R-PEAKS IN FILE"
            )
            return row

        first_rpeak_s = float(
            rpeak_timestamps[0]
        )

        last_rpeak_s = float(
            rpeak_timestamps[-1]
        )

        row["first_rpeak_file_s"] = (
            first_rpeak_s
        )

        row["last_rpeak_file_s"] = (
            last_rpeak_s
        )

        timestamp_differences = np.diff(
            rpeak_timestamps
        )

        if not np.all(
            timestamp_differences > 0
        ):
            row["window_status"] = "FAIL"
            row["rr_qc_status"] = "FAIL"
            row["failure_reason"] = (
                "R-PEAK TIMESTAMPS NOT STRICTLY "
                "INCREASING"
            )
            return row

        # =====================================================
        # FROZEN COMMON INTERVAL
        #
        # Phase 4C source-of-truth:
        # common usable information across EEG, HR,
        # and released R-peak timing.
        # =====================================================

        common_start_s = 0.0

        common_end_s = min(
            eeg_duration_s,
            hr_duration_s,
            last_rpeak_s,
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

        if (
            common_duration_s
            < window_length_s
        ):
            row["window_status"] = "FAIL"
            row["rr_qc_status"] = "NOT_EVALUATED"
            row["failure_reason"] = (
                "COMMON DURATION BELOW "
                f"{window_length_s:.1f} S: "
                f"{common_duration_s:.6f}"
            )
            return row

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

        row["window_status"] = "PASS"

        # =====================================================
        # R-PEAKS INSIDE IDENTICAL 120-S WINDOW
        # =====================================================

        peaks_in_window = (
            rpeak_timestamps[
                (
                    rpeak_timestamps
                    >= window_start_s
                )
                & (
                    rpeak_timestamps
                    < window_end_s
                )
            ]
        )

        rpeaks_in_window = int(
            len(peaks_in_window)
        )

        row["rpeaks_in_window"] = (
            rpeaks_in_window
        )

        if rpeaks_in_window < 2:
            row["rr_qc_status"] = "FAIL"
            row["failure_reason"] = (
                "FEWER THAN TWO R-PEAKS "
                "IN 120-S WINDOW"
            )
            return row

        # =====================================================
        # RR INTERVALS
        # =====================================================

        rr = np.diff(
            peaks_in_window
        )

        total_rr_count = int(
            len(rr)
        )

        valid_mask = (
            (rr >= min_rr_s)
            & (rr <= max_rr_s)
        )

        valid_rr_count = int(
            np.sum(valid_mask)
        )

        invalid_rr_count = int(
            total_rr_count
            - valid_rr_count
        )

        if total_rr_count > 0:
            valid_rr_proportion = (
                valid_rr_count
                / total_rr_count
            )
        else:
            valid_rr_proportion = 0.0

        row["total_rr_count"] = (
            total_rr_count
        )

        row["valid_rr_count"] = (
            valid_rr_count
        )

        row["invalid_rr_count"] = (
            invalid_rr_count
        )

        row["valid_rr_proportion"] = (
            valid_rr_proportion
        )

        row["rr_min_all_s"] = (
            float(np.min(rr))
            if total_rr_count > 0
            else np.nan
        )

        row["rr_max_all_s"] = (
            float(np.max(rr))
            if total_rr_count > 0
            else np.nan
        )

        invalid_rr = rr[
            ~valid_mask
        ]

        row["invalid_rr_values_s"] = (
            "|".join(
                f"{value:.6f}"
                for value in invalid_rr
            )
        )

        # =====================================================
        # NUMERICAL DEFINABILITY ONLY
        #
        # We do NOT save RMSSD or SDNN values here.
        # =====================================================

        sdnn_defined = (
            valid_rr_count >= 2
        )

        if len(valid_mask) >= 2:
            adjacent_valid_pairs = (
                valid_mask[:-1]
                & valid_mask[1:]
            )

            rmssd_defined = bool(
                np.any(
                    adjacent_valid_pairs
                )
            )

        else:
            rmssd_defined = False

        row["sdnn_defined"] = (
            sdnn_defined
        )

        row["rmssd_defined"] = (
            rmssd_defined
        )

        # =====================================================
        # APPLY PREDECLARED RULE EXACTLY
        # =====================================================

        reasons = []

        if (
            valid_rr_count
            < minimum_valid_rr_count
        ):
            reasons.append(
                "VALID_RR_COUNT_BELOW_MINIMUM"
            )

        if (
            valid_rr_proportion
            < minimum_valid_rr_proportion
        ):
            reasons.append(
                "VALID_RR_PROPORTION_BELOW_MINIMUM"
            )

        if not rmssd_defined:
            reasons.append(
                "RMSSD_NOT_NUMERICALLY_DEFINED"
            )

        if not sdnn_defined:
            reasons.append(
                "SDNN_NOT_NUMERICALLY_DEFINED"
            )

        if reasons:
            row["rr_qc_status"] = "FAIL"
            row["failure_reason"] = "|".join(
                reasons
            )

        else:
            row["rr_qc_status"] = "PASS"
            row["failure_reason"] = ""

        return row

    except Exception as exc:
        if (
            row["window_status"]
            == "NOT_EVALUATED"
        ):
            row["window_status"] = "FAIL"

        row["rr_qc_status"] = "FAIL"

        row["failure_reason"] = (
            f"{type(exc).__name__}: {exc}"
        )

        return row


def main() -> None:
    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    feature_config_path = (
        project_root
        / "config"
        / "feature_config.json"
    )

    rr_rule_path = (
        project_root
        / "config"
        / "rr_qc_rule.json"
    )

    config = load_json(
        feature_config_path
    )

    rr_rule = load_json(
        rr_rule_path
    )

    dataset_root = Path(
        config["dataset_root"]
    )

    if not dataset_root.exists():
        fail(
            f"Dataset root does not exist: "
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
            "window"
        ][
            "length_s"
        ]
    )

    valid_rule = rr_rule[
        "valid_rr_rule"
    ]

    min_rr_s = float(
        valid_rule[
            "minimum_rr_s"
        ]
    )

    max_rr_s = float(
        valid_rule[
            "maximum_rr_s"
        ]
    )

    minimum_valid_rr_count = int(
        valid_rule[
            "minimum_valid_rr_count"
        ]
    )

    minimum_valid_rr_proportion = float(
        valid_rule[
            "minimum_valid_rr_proportion"
        ]
    )

    print("=" * 78)
    print("PHASE 5 — FULL FROZEN-COHORT RR QC")
    print("=" * 78)

    print(
        "Rule status: "
        f"{rr_rule.get('status')}"
    )

    print(
        f"RR validity range: "
        f"{min_rr_s:.2f}–{max_rr_s:.2f} s"
    )

    print(
        f"Minimum valid RR count: "
        f"{minimum_valid_rr_count}"
    )

    print(
        f"Minimum valid proportion: "
        f"{minimum_valid_rr_proportion:.2f}"
    )

    print(
        f"Frozen window: "
        f"{window_length_s:.1f} s"
    )

    print()

    rows = []

    expected_counts = {}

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

        frozen_n = int(
            experiment_config[
                "frozen_n"
            ]
        )

        videos_per_condition = int(
            experiment_config[
                "expected_videos_per_condition"
            ]
        )

        expected_feature_rows = int(
            experiment_config[
                "expected_feature_rows"
            ]
        )

        if (
            len(participants)
            != frozen_n
        ):
            fail(
                f"Experiment {experiment_number}: "
                f"frozen_n={frozen_n}, but "
                f"{len(participants)} participant IDs "
                f"are listed."
            )

        generated_expected_rows = (
            len(participants)
            * 2
            * videos_per_condition
        )

        if (
            generated_expected_rows
            != expected_feature_rows
        ):
            fail(
                f"Experiment {experiment_number}: "
                f"generated expected rows="
                f"{generated_expected_rows}, "
                f"configured expected_feature_rows="
                f"{expected_feature_rows}."
            )

        expected_counts[
            experiment_number
        ] = expected_feature_rows

        for participant in participants:
            for session in [
                "ses-01",
                "ses-02",
            ]:
                for stimulus_number in range(
                    1,
                    videos_per_condition + 1,
                ):
                    result = inspect_trial(
                        experiment_number=(
                            experiment_number
                        ),
                        experiment_root=(
                            experiment_root
                        ),
                        participant=(
                            participant
                        ),
                        session=session,
                        stimulus_number=(
                            stimulus_number
                        ),
                        hr_rate_hz=(
                            hr_rate_hz
                        ),
                        window_length_s=(
                            window_length_s
                        ),
                        min_rr_s=(
                            min_rr_s
                        ),
                        max_rr_s=(
                            max_rr_s
                        ),
                        minimum_valid_rr_count=(
                            minimum_valid_rr_count
                        ),
                        minimum_valid_rr_proportion=(
                            minimum_valid_rr_proportion
                        ),
                    )

                    rows.append(
                        result
                    )

    df = pd.DataFrame(
        rows
    )

    qc_dir = (
        project_root
        / "outputs"
        / "qc"
    )

    qc_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        qc_dir
        / "rr_qc_all_trials.csv"
    )

    summary_path = (
        qc_dir
        / "rr_qc_summary.json"
    )

    df.to_csv(
        csv_path,
        index=False,
    )

    expected_total = int(
        sum(
            expected_counts.values()
        )
    )

    actual_total = int(
        len(df)
    )

    if (
        actual_total
        != expected_total
    ):
        fail(
            f"Expected {expected_total} rows, "
            f"generated {actual_total}."
        )

    pass_count = int(
        (
            df["rr_qc_status"]
            == "PASS"
        ).sum()
    )

    fail_count = int(
        (
            df["rr_qc_status"]
            == "FAIL"
        ).sum()
    )

    not_evaluated_count = int(
        (
            df["rr_qc_status"]
            == "NOT_EVALUATED"
        ).sum()
    )

    derivative_missing_count = int(
        (
            ~df[
                "derivative_eeg_exists"
            ].astype(bool)
        ).sum()
    )

    reason_counts = Counter()

    for value in df.loc[
        df["rr_qc_status"]
        != "PASS",
        "failure_reason",
    ].fillna(""):
        if str(value).strip():
            reason_counts[
                str(value)
            ] += 1

    experiment_summaries = {}

    for experiment_number in [
        2,
        3,
    ]:
        subset = df[
            df["experiment"]
            == experiment_number
        ]

        experiment_summaries[
            str(experiment_number)
        ] = {
            "expected_trials": int(
                expected_counts[
                    str(experiment_number)
                ]
            ),
            "qc_rows": int(
                len(subset)
            ),
            "pass": int(
                (
                    subset["rr_qc_status"]
                    == "PASS"
                ).sum()
            ),
            "fail": int(
                (
                    subset["rr_qc_status"]
                    == "FAIL"
                ).sum()
            ),
            "not_evaluated": int(
                (
                    subset["rr_qc_status"]
                    == "NOT_EVALUATED"
                ).sum()
            ),
            "derivative_eeg_missing": int(
                (
                    ~subset[
                        "derivative_eeg_exists"
                    ].astype(bool)
                ).sum()
            ),
        }

    evaluated = df[
        df["total_rr_count"]
        .notna()
    ].copy()

    descriptive = {}

    if not evaluated.empty:
        descriptive = {
            "total_rr_count_min": int(
                evaluated[
                    "total_rr_count"
                ].min()
            ),
            "total_rr_count_max": int(
                evaluated[
                    "total_rr_count"
                ].max()
            ),
            "valid_rr_count_min": int(
                evaluated[
                    "valid_rr_count"
                ].min()
            ),
            "valid_rr_count_max": int(
                evaluated[
                    "valid_rr_count"
                ].max()
            ),
            "valid_rr_proportion_min": float(
                evaluated[
                    "valid_rr_proportion"
                ].min()
            ),
            "valid_rr_proportion_max": float(
                evaluated[
                    "valid_rr_proportion"
                ].max()
            ),
            "observed_rr_min_s": float(
                evaluated[
                    "rr_min_all_s"
                ].min()
            ),
            "observed_rr_max_s": float(
                evaluated[
                    "rr_max_all_s"
                ].max()
            ),
        }

    summary = {
        "phase": (
            "Phase 5 — Local Data Pipeline "
            "Implementation"
        ),
        "step": (
            "4 — Full frozen-cohort RR QC "
            "validation"
        ),
        "status": (
            "PENDING REVIEW — DO NOT MARK "
            "FROZEN UNTIL OUTPUT IS REVIEWED"
        ),
        "rule_source": (
            "config/rr_qc_rule.json"
        ),
        "rule": {
            "minimum_rr_s": (
                min_rr_s
            ),
            "maximum_rr_s": (
                max_rr_s
            ),
            "minimum_valid_rr_count": (
                minimum_valid_rr_count
            ),
            "minimum_valid_rr_proportion": (
                minimum_valid_rr_proportion
            ),
            "window_length_s": (
                window_length_s
            ),
        },
        "expected_total_trials": (
            expected_total
        ),
        "qc_rows_generated": (
            actual_total
        ),
        "total_pass": (
            pass_count
        ),
        "total_fail": (
            fail_count
        ),
        "total_not_evaluated": (
            not_evaluated_count
        ),
        "derivative_eeg_missing_count": (
            derivative_missing_count
        ),
        "failure_reason_counts": dict(
            reason_counts
        ),
        "experiments": (
            experiment_summaries
        ),
        "rr_descriptive_range": (
            descriptive
        ),
        "important_note": (
            "No condition comparisons, final "
            "HRV feature values, EEG spectral "
            "features, model fitting, modality "
            "comparison, balanced accuracy, or "
            "macro-F1 were computed."
        ),
    }

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )

    print("=" * 78)
    print("FULL-COHORT RR QC COMPLETE")
    print("=" * 78)

    print(
        f"Expected trial rows: "
        f"{expected_total}"
    )

    print(
        f"QC rows generated: "
        f"{actual_total}"
    )

    print()

    for experiment_number in [
        "2",
        "3",
    ]:
        values = (
            experiment_summaries[
                experiment_number
            ]
        )

        print(
            f"Experiment "
            f"{experiment_number}:"
        )

        print(
            f"  Expected: "
            f"{values['expected_trials']}"
        )

        print(
            f"  PASS: "
            f"{values['pass']}"
        )

        print(
            f"  FAIL: "
            f"{values['fail']}"
        )

        print(
            f"  NOT EVALUATED: "
            f"{values['not_evaluated']}"
        )

        print(
            "  Derivative EEG missing "
            f"(non-RR issue): "
            f"{values['derivative_eeg_missing']}"
        )

        print()

    print(
        f"TOTAL PASS: "
        f"{pass_count}"
    )

    print(
        f"TOTAL FAIL: "
        f"{fail_count}"
    )

    print(
        f"TOTAL NOT EVALUATED: "
        f"{not_evaluated_count}"
    )

    print()

    if not evaluated.empty:
        print(
            "SIGNAL-QUALITY DESCRIPTIVE RANGE"
        )

        print(
            "  total RR count: "
            f"{descriptive['total_rr_count_min']}"
            " to "
            f"{descriptive['total_rr_count_max']}"
        )

        print(
            "  valid RR count: "
            f"{descriptive['valid_rr_count_min']}"
            " to "
            f"{descriptive['valid_rr_count_max']}"
        )

        print(
            "  valid RR proportion: "
            f"{descriptive['valid_rr_proportion_min']:.6f}"
            " to "
            f"{descriptive['valid_rr_proportion_max']:.6f}"
        )

        print(
            "  observed RR minimum: "
            f"{descriptive['observed_rr_min_s']:.6f} s"
        )

        print(
            "  observed RR maximum: "
            f"{descriptive['observed_rr_max_s']:.6f} s"
        )

        print()

    if reason_counts:
        print("NON-PASS REASON COUNTS")

        for reason, count in sorted(
            reason_counts.items(),
            key=lambda item: (
                -item[1],
                item[0],
            ),
        ):
            print(
                f"  {count}: {reason}"
            )

        print()

    non_pass = df[
        df["rr_qc_status"]
        != "PASS"
    ]

    if not non_pass.empty:
        print("NON-PASS TRIALS")

        for _, trial in (
            non_pass.iterrows()
        ):
            print(
                f"  Exp {trial['experiment']} | "
                f"{trial['participant_id']} | "
                f"{trial['session']} | "
                f"{trial['stimulus']} | "
                f"{trial['rr_qc_status']} | "
                f"{trial['failure_reason']}"
            )

        print()

    missing_derivative = df[
        ~df[
            "derivative_eeg_exists"
        ].astype(bool)
    ]

    if not missing_derivative.empty:
        print(
            "NON-RR PIPELINE NOTES"
        )

        for _, trial in (
            missing_derivative.iterrows()
        ):
            print(
                f"  Exp {trial['experiment']} | "
                f"{trial['participant_id']} | "
                f"{trial['session']} | "
                f"{trial['stimulus']} | "
                f"derivative EEG missing"
            )

        print()

    print(
        f"CSV: {csv_path}"
    )

    print(
        f"Summary: {summary_path}"
    )

    print()

    print(
        "No condition comparisons, final HRV "
        "feature values, EEG spectral features, "
        "model training, or performance metrics "
        "were computed."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as exc:
        print(
            "\nPHASE 5 FULL-COHORT RR QC FAILED\n"
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)