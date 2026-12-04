"""
Phase 5 Amendment — EEG Source Sensitivity Audit

Purpose
-------
Compare the non-derivative released EEG BDF and derivative EEG BDF
WITHOUT using condition separation or classifier performance.

The audit:

1. Uses the exact V1 frozen 120-s windows.
2. Recomputes the 12 V1 EEG features from the non-derivative BDF.
3. Verifies that the standalone audit reproduces the frozen V1 features.
4. Where the derivative BDF exists, computes the same 12 features.
5. Quantifies decoded-signal and feature differences.
6. Does NOT train a model or compare Attend vs Distract.

Expected complete dataset:
    466 frozen rows
    465 derivative/non-derivative pairs
    1 missing derivative:
        Exp3 / sub-17 / ses-02 / stim02
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXP_ROOTS = {
    2: Path(r"../data/experiment2"),
    3: Path(r"../data/experiment3"),
}

V1_ARCHIVE = (
    PROJECT_ROOT
    / "archive"
    / "phase5_v1_non_derivative"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "amendment_eeg_source"
)

WINDOW_SECONDS = 120.0
EXPECTED_SFREQ = 128.0
NPERSEG = 512
NOVERLAP = 256
NFFT = 512

RAW_REPRODUCTION_TOL = 1e-8


EEG_FEATURES = [
    "eeg_theta_frontal_log10_power",
    "eeg_theta_central_log10_power",
    "eeg_theta_parietal_log10_power",
    "eeg_theta_occipital_log10_power",
    "eeg_alpha_frontal_log10_power",
    "eeg_alpha_central_log10_power",
    "eeg_alpha_parietal_log10_power",
    "eeg_alpha_occipital_log10_power",
    "eeg_beta_frontal_log10_power",
    "eeg_beta_central_log10_power",
    "eeg_beta_parietal_log10_power",
    "eeg_beta_occipital_log10_power",
]


REGIONS = {
    "frontal": [
        "Fp1", "Fpz", "Fp2",
        "AF7", "AF3", "Afz", "AF4", "AF8",
        "F1", "F3", "F5", "F7",
        "Fz", "F2", "F4", "F6", "F8",
    ],

    "central": [
        "FT7", "FT8",
        "FC5", "FC3", "FC1", "FCz",
        "FC2", "FC4", "FC6",
        "C1", "C3", "C5", "Cz",
        "C2", "C4", "C6",
        "T7", "T8",
    ],

    "parietal": [
        "TP7", "TP8",
        "CP5", "CP3", "CP1", "CPz",
        "CP2", "CP4", "CP6",
        "P1", "P3", "P5", "P7", "P9",
        "Pz", "P2", "P4", "P6", "P8", "P10",
    ],

    "occipital": [
        "PO7", "PO3", "POz", "PO4", "PO8",
        "O1", "Oz", "O2", "Iz",
    ],
}


BANDS = {
    "theta": (4.0, 8.0, False),
    "alpha": (8.0, 13.0, False),
    "beta": (13.0, 30.0, True),
}


def integrate_psd(
    psd: np.ndarray,
    freqs: np.ndarray,
    axis: int = -1,
) -> np.ndarray:

    if hasattr(np, "trapezoid"):
        return np.trapezoid(
            psd,
            x=freqs,
            axis=axis,
        )

    return np.trapz(
        psd,
        x=freqs,
        axis=axis,
    )


def trial_to_stimulus(
    trial_value: object,
) -> str:

    text = str(trial_value)

    digits = "".join(
        character
        for character in text
        if character.isdigit()
    )

    if not digits:
        raise ValueError(
            f"Cannot parse trial: {trial_value}"
        )

    return f"stim{int(digits):02d}"


def source_paths(
    experiment: int,
    participant: str,
    session: str,
    stimulus: str,
) -> tuple[Path, Path]:

    root = EXP_ROOTS[
        experiment
    ]

    base_name = (
        f"{participant}_"
        f"{session}_"
        f"task-{stimulus}"
    )

    non_derivative = (
        root
        / participant
        / session
        / "eeg"
        / f"{base_name}_eeg.bdf"
    )

    derivative = (
        root
        / "derivatives"
        / participant
        / session
        / "eeg"
        / f"{base_name}_desc-eeg.bdf"
    )

    return (
        non_derivative,
        derivative,
    )


def window_indices(
    start_s: float,
    end_s: float,
    sfreq: float,
) -> tuple[int, int]:

    start_index = int(
        np.ceil(
            start_s * sfreq
        )
    )

    end_index = int(
        np.ceil(
            end_s * sfreq
        )
    )

    return (
        start_index,
        end_index,
    )


def extract_window(
    raw: mne.io.BaseRaw,
    start_s: float,
    end_s: float,
) -> np.ndarray:

    sfreq = float(
        raw.info["sfreq"]
    )

    start_index, end_index = (
        window_indices(
            start_s,
            end_s,
            sfreq,
        )
    )

    if end_index > raw.n_times:

        raise RuntimeError(
            "Window extends beyond EEG file: "
            f"end_index={end_index}, "
            f"n_times={raw.n_times}"
        )

    data = raw.get_data(
        start=start_index,
        stop=end_index,
    )

    expected_samples = int(
        round(
            WINDOW_SECONDS
            * sfreq
        )
    )

    if data.shape[1] != expected_samples:

        raise RuntimeError(
            "Unexpected EEG window sample count: "
            f"{data.shape[1]} "
            f"!= {expected_samples}"
        )

    return data


def compute_eeg_features(
    data: np.ndarray,
    ch_names: list[str],
    sfreq: float,
) -> dict[str, float]:

    if not math.isclose(
        sfreq,
        EXPECTED_SFREQ,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):

        raise RuntimeError(
            f"Unexpected sampling rate: "
            f"{sfreq}"
        )

    if len(ch_names) != 64:

        raise RuntimeError(
            f"Expected 64 EEG channels, "
            f"found {len(ch_names)}"
        )

    if data.shape[0] != 64:

        raise RuntimeError(
            f"Expected data with 64 channels, "
            f"found {data.shape[0]}"
        )

    channel_index = {
        name: index
        for index, name
        in enumerate(ch_names)
    }

    required_channels = {
        channel
        for channels
        in REGIONS.values()
        for channel in channels
    }

    missing_channels = sorted(
        required_channels
        - set(ch_names)
    )

    if missing_channels:

        raise RuntimeError(
            "Missing required channels: "
            f"{missing_channels}"
        )

    freqs, psd = welch(
        data,
        fs=sfreq,
        window="hann",
        nperseg=NPERSEG,
        noverlap=NOVERLAP,
        nfft=NFFT,
        detrend="constant",
        return_onesided=True,
        scaling="density",
        axis=-1,
        average="mean",
    )

    features = {}

    for band_name, (
        low_hz,
        high_hz,
        include_high,
    ) in BANDS.items():

        if include_high:

            mask = (
                (freqs >= low_hz)
                & (freqs <= high_hz)
            )

        else:

            mask = (
                (freqs >= low_hz)
                & (freqs < high_hz)
            )

        selected_freqs = (
            freqs[
                mask
            ]
        )

        selected_psd = (
            psd[
                :,
                mask
            ]
        )

        band_power = (
            integrate_psd(
                selected_psd,
                selected_freqs,
                axis=-1,
            )
        )

        if (
            not np.isfinite(
                band_power
            ).all()
            or np.any(
                band_power <= 0
            )
        ):

            raise RuntimeError(
                f"Invalid {band_name} "
                "band power."
            )

        channel_log_power = (
            np.log10(
                band_power
            )
        )

        for region_name, (
            channels
        ) in REGIONS.items():

            indices = [
                channel_index[
                    channel
                ]
                for channel
                in channels
            ]

            value = float(
                np.mean(
                    channel_log_power[
                        indices
                    ]
                )
            )

            features[
                (
                    f"eeg_{band_name}_"
                    f"{region_name}_"
                    "log10_power"
                )
            ] = value

    if list(
        features.keys()
    ) != EEG_FEATURES:

        raise RuntimeError(
            "Feature order mismatch."
        )

    return features


def channelwise_correlations(
    first: np.ndarray,
    second: np.ndarray,
) -> np.ndarray:

    first_centered = (
        first
        - first.mean(
            axis=1,
            keepdims=True,
        )
    )

    second_centered = (
        second
        - second.mean(
            axis=1,
            keepdims=True,
        )
    )

    numerator = np.sum(
        first_centered
        * second_centered,
        axis=1,
    )

    denominator = np.sqrt(
        np.sum(
            first_centered ** 2,
            axis=1,
        )
        *
        np.sum(
            second_centered ** 2,
            axis=1,
        )
    )

    correlations = np.full(
        first.shape[0],
        np.nan,
        dtype=float,
    )

    valid = (
        denominator > 0
    )

    correlations[
        valid
    ] = (
        numerator[
            valid
        ]
        /
        denominator[
            valid
        ]
    )

    return correlations


def pearson_r(
    first: np.ndarray,
    second: np.ndarray,
) -> float:

    if (
        len(first) < 2
        or np.std(first) == 0
        or np.std(second) == 0
    ):
        return float("nan")

    return float(
        np.corrcoef(
            first,
            second,
        )[0, 1]
    )


def load_v1_tables() -> pd.DataFrame:

    paths = [
        (
            V1_ARCHIVE
            / "exp2_features.csv"
        ),
        (
            V1_ARCHIVE
            / "exp3_features.csv"
        ),
    ]

    for path in paths:

        if not path.exists():

            raise FileNotFoundError(
                "V1 archive feature table missing: "
                f"{path}"
            )

    exp2 = pd.read_csv(
        paths[0]
    )

    exp3 = pd.read_csv(
        paths[1]
    )

    combined = pd.concat(
        [
            exp2,
            exp3,
        ],
        ignore_index=True,
    )

    return combined


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Optional number of rows "
            "for a small validation run."
        ),
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_df = (
        load_v1_tables()
    )

    if len(
        source_df
    ) != 466:

        raise RuntimeError(
            "Expected 466 V1 rows; "
            f"found {len(source_df)}"
        )

    if args.limit is not None:

        audit_df = (
            source_df
            .head(
                args.limit
            )
            .copy()
        )

    else:

        audit_df = (
            source_df
            .copy()
        )

    print("=" * 78)
    print(
        "PHASE 5 AMENDMENT — "
        "EEG SOURCE SENSITIVITY AUDIT"
    )
    print("=" * 78)

    print(
        f"Rows scheduled: "
        f"{len(audit_df)}"
    )

    print(
        "Condition labels are not used "
        "for comparison."
    )

    print(
        "No model fitting will occur."
    )

    print()

    trial_results = []

    for row_number, (
        _
        ,
        row
    ) in enumerate(
        audit_df.iterrows(),
        start=1,
    ):

        experiment = int(
            row[
                "experiment"
            ]
        )

        participant = str(
            row[
                "participant_id"
            ]
        )

        session = str(
            row[
                "session"
            ]
        )

        trial = str(
            row[
                "trial"
            ]
        )

        stimulus = (
            trial_to_stimulus(
                trial
            )
        )

        start_s = float(
            row[
                "window_start_s"
            ]
        )

        end_s = float(
            row[
                "window_end_s"
            ]
        )

        print(
            f"[{row_number:03d}/"
            f"{len(audit_df):03d}] "
            f"Exp{experiment} | "
            f"{participant} | "
            f"{session} | "
            f"{stimulus}"
        )

        non_derivative_path, (
            derivative_path
        ) = source_paths(
            experiment,
            participant,
            session,
            stimulus,
        )

        result = {
            "experiment": experiment,
            "participant_id": participant,
            "session": session,
            "trial": trial,
            "stimulus": stimulus,
            "window_start_s": start_s,
            "window_end_s": end_s,
            "non_derivative_path":
                str(
                    non_derivative_path
                ),
            "derivative_path":
                str(
                    derivative_path
                ),
            "non_derivative_exists":
                non_derivative_path.exists(),
            "derivative_exists":
                derivative_path.exists(),
            "status": None,
            "failure_reason": "",
        }

        try:

            if not (
                non_derivative_path.exists()
            ):

                raise FileNotFoundError(
                    "NON_DERIVATIVE_MISSING"
                )

            non_derivative_raw = (
                mne.io.read_raw_bdf(
                    non_derivative_path,
                    preload=False,
                    verbose="ERROR",
                )
            )

            non_derivative_sfreq = (
                float(
                    non_derivative_raw
                    .info[
                        "sfreq"
                    ]
                )
            )

            non_derivative_data = (
                extract_window(
                    non_derivative_raw,
                    start_s,
                    end_s,
                )
            )

            non_derivative_features = (
                compute_eeg_features(
                    non_derivative_data,
                    list(
                        non_derivative_raw
                        .ch_names
                    ),
                    non_derivative_sfreq,
                )
            )

            stored_v1 = np.array(
                [
                    float(
                        row[
                            feature
                        ]
                    )
                    for feature
                    in EEG_FEATURES
                ],
                dtype=float,
            )

            recomputed_v1 = np.array(
                [
                    non_derivative_features[
                        feature
                    ]
                    for feature
                    in EEG_FEATURES
                ],
                dtype=float,
            )

            raw_reproduction_abs_diff = (
                np.abs(
                    recomputed_v1
                    - stored_v1
                )
            )

            result[
                "raw_reproduction_max_abs_diff"
            ] = float(
                np.max(
                    raw_reproduction_abs_diff
                )
            )

            result[
                "raw_reproduction_mean_abs_diff"
            ] = float(
                np.mean(
                    raw_reproduction_abs_diff
                )
            )

            result[
                "raw_reproduction_pass"
            ] = bool(
                np.all(
                    raw_reproduction_abs_diff
                    <= RAW_REPRODUCTION_TOL
                )
            )

            for feature in EEG_FEATURES:

                result[
                    f"non_derivative__{feature}"
                ] = (
                    non_derivative_features[
                        feature
                    ]
                )

            if not derivative_path.exists():

                result[
                    "status"
                ] = "MISSING_DERIVATIVE"

                trial_results.append(
                    result
                )

                continue

            derivative_raw = (
                mne.io.read_raw_bdf(
                    derivative_path,
                    preload=False,
                    verbose="ERROR",
                )
            )

            derivative_sfreq = float(
                derivative_raw.info[
                    "sfreq"
                ]
            )

            result[
                "non_derivative_sfreq_hz"
            ] = non_derivative_sfreq

            result[
                "derivative_sfreq_hz"
            ] = derivative_sfreq

            result[
                "non_derivative_n_times"
            ] = int(
                non_derivative_raw
                .n_times
            )

            result[
                "derivative_n_times"
            ] = int(
                derivative_raw
                .n_times
            )

            result[
                "channel_order_equal"
            ] = bool(
                list(
                    non_derivative_raw
                    .ch_names
                )
                ==
                list(
                    derivative_raw
                    .ch_names
                )
            )

            if not math.isclose(
                non_derivative_sfreq,
                derivative_sfreq,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):

                raise RuntimeError(
                    "SOURCE_SFREQ_MISMATCH"
                )

            if not result[
                "channel_order_equal"
            ]:

                raise RuntimeError(
                    "SOURCE_CHANNEL_ORDER_MISMATCH"
                )

            derivative_data = (
                extract_window(
                    derivative_raw,
                    start_s,
                    end_s,
                )
            )

            if (
                derivative_data.shape
                !=
                non_derivative_data.shape
            ):

                raise RuntimeError(
                    "SOURCE_WINDOW_SHAPE_MISMATCH"
                )

            derivative_features = (
                compute_eeg_features(
                    derivative_data,
                    list(
                        derivative_raw
                        .ch_names
                    ),
                    derivative_sfreq,
                )
            )

            signal_difference = (
                derivative_data
                - non_derivative_data
            )

            # MNE returns EEG in SI units (V).
            # Convert descriptive signal differences
            # to microvolts for readability.
            signal_difference_uv = (
                signal_difference
                * 1e6
            )

            non_derivative_uv = (
                non_derivative_data
                * 1e6
            )

            derivative_uv = (
                derivative_data
                * 1e6
            )

            result[
                "signal_mae_uv"
            ] = float(
                np.mean(
                    np.abs(
                        signal_difference_uv
                    )
                )
            )

            result[
                "signal_rmse_uv"
            ] = float(
                np.sqrt(
                    np.mean(
                        signal_difference_uv
                        ** 2
                    )
                )
            )

            result[
                "signal_max_abs_diff_uv"
            ] = float(
                np.max(
                    np.abs(
                        signal_difference_uv
                    )
                )
            )

            result[
                "non_derivative_rms_uv"
            ] = float(
                np.sqrt(
                    np.mean(
                        non_derivative_uv
                        ** 2
                    )
                )
            )

            result[
                "derivative_rms_uv"
            ] = float(
                np.sqrt(
                    np.mean(
                        derivative_uv
                        ** 2
                    )
                )
            )

            if (
                result[
                    "derivative_rms_uv"
                ]
                > 0
            ):

                result[
                    "normalized_rmse_vs_derivative_rms"
                ] = (
                    result[
                        "signal_rmse_uv"
                    ]
                    /
                    result[
                        "derivative_rms_uv"
                    ]
                )

            else:

                result[
                    "normalized_rmse_vs_derivative_rms"
                ] = float(
                    "nan"
                )

            correlations = (
                channelwise_correlations(
                    non_derivative_data,
                    derivative_data,
                )
            )

            result[
                "channel_corr_median"
            ] = float(
                np.nanmedian(
                    correlations
                )
            )

            result[
                "channel_corr_min"
            ] = float(
                np.nanmin(
                    correlations
                )
            )

            result[
                "exact_sample_fraction"
            ] = float(
                np.mean(
                    non_derivative_data
                    ==
                    derivative_data
                )
            )

            feature_abs_differences = []

            for feature in EEG_FEATURES:

                raw_value = float(
                    non_derivative_features[
                        feature
                    ]
                )

                derivative_value = float(
                    derivative_features[
                        feature
                    ]
                )

                difference = (
                    derivative_value
                    - raw_value
                )

                result[
                    f"derivative__{feature}"
                ] = derivative_value

                result[
                    f"diff_derivative_minus_non_derivative__{feature}"
                ] = difference

                result[
                    f"abs_diff__{feature}"
                ] = abs(
                    difference
                )

                feature_abs_differences.append(
                    abs(
                        difference
                    )
                )

            result[
                "feature_mean_abs_diff_log10"
            ] = float(
                np.mean(
                    feature_abs_differences
                )
            )

            result[
                "feature_max_abs_diff_log10"
            ] = float(
                np.max(
                    feature_abs_differences
                )
            )

            result[
                "status"
            ] = "PAIR_COMPARISON_PASS"

        except Exception as exc:

            result[
                "status"
            ] = "FAIL"

            result[
                "failure_reason"
            ] = (
                f"{type(exc).__name__}: "
                f"{exc}"
            )

        trial_results.append(
            result
        )

    result_df = pd.DataFrame(
        trial_results
    )

    trial_output = (
        OUTPUT_DIR
        / "eeg_source_sensitivity_trial_level.csv"
    )

    result_df.to_csv(
        trial_output,
        index=False,
    )

    comparison_df = result_df[
        result_df[
            "status"
        ]
        ==
        "PAIR_COMPARISON_PASS"
    ].copy()

    feature_summary_rows = []

    for feature in EEG_FEATURES:

        raw_column = (
            f"non_derivative__"
            f"{feature}"
        )

        derivative_column = (
            f"derivative__"
            f"{feature}"
        )

        difference_column = (
            "diff_derivative_minus_"
            "non_derivative__"
            f"{feature}"
        )

        raw_values = (
            comparison_df[
                raw_column
            ]
            .to_numpy(
                dtype=float
            )
        )

        derivative_values = (
            comparison_df[
                derivative_column
            ]
            .to_numpy(
                dtype=float
            )
        )

        differences = (
            comparison_df[
                difference_column
            ]
            .to_numpy(
                dtype=float
            )
        )

        absolute_differences = (
            np.abs(
                differences
            )
        )

        feature_summary_rows.append(
            {
                "feature": feature,
                "n_pairs": int(
                    len(
                        differences
                    )
                ),
                "mean_derivative_minus_non_derivative_log10":
                    float(
                        np.mean(
                            differences
                        )
                    ),
                "median_derivative_minus_non_derivative_log10":
                    float(
                        np.median(
                            differences
                        )
                    ),
                "mean_abs_diff_log10":
                    float(
                        np.mean(
                            absolute_differences
                        )
                    ),
                "median_abs_diff_log10":
                    float(
                        np.median(
                            absolute_differences
                        )
                    ),
                "p95_abs_diff_log10":
                    float(
                        np.percentile(
                            absolute_differences,
                            95,
                        )
                    ),
                "max_abs_diff_log10":
                    float(
                        np.max(
                            absolute_differences
                        )
                    ),
                "pearson_r":
                    pearson_r(
                        raw_values,
                        derivative_values,
                    ),
            }
        )

    feature_summary_df = (
        pd.DataFrame(
            feature_summary_rows
        )
    )

    feature_summary_output = (
        OUTPUT_DIR
        / "eeg_source_sensitivity_feature_summary.csv"
    )

    feature_summary_df.to_csv(
        feature_summary_output,
        index=False,
    )

    missing_derivative_df = (
        result_df[
            result_df[
                "status"
            ]
            ==
            "MISSING_DERIVATIVE"
        ]
    )

    fail_df = (
        result_df[
            result_df[
                "status"
            ]
            ==
            "FAIL"
        ]
    )

    reproduction_available = (
        result_df[
            "raw_reproduction_pass"
        ]
        .dropna()
    )

    reproduction_pass_count = int(
        (
            reproduction_available
            == True
        ).sum()
    )

    reproduction_fail_count = int(
        (
            reproduction_available
            == False
        ).sum()
    )

    if len(
        reproduction_available
    ):

        max_reproduction_difference = float(
            result_df[
                "raw_reproduction_max_abs_diff"
            ]
            .dropna()
            .max()
        )

    else:

        max_reproduction_difference = None

    summary = {
        "phase": (
            "Phase 5 Amendment — "
            "EEG Source Sensitivity Audit"
        ),
        "status": (
            "PENDING INTERPRETATION"
        ),
        "rows_scheduled": int(
            len(
                audit_df
            )
        ),
        "full_expected_rows": 466,
        "pair_comparison_pass_count": int(
            len(
                comparison_df
            )
        ),
        "missing_derivative_count": int(
            len(
                missing_derivative_df
            )
        ),
        "failed_comparison_count": int(
            len(
                fail_df
            )
        ),
        "raw_v1_reproduction": {
            "tolerance": (
                RAW_REPRODUCTION_TOL
            ),
            "evaluated_rows": int(
                len(
                    reproduction_available
                )
            ),
            "pass_count": (
                reproduction_pass_count
            ),
            "fail_count": (
                reproduction_fail_count
            ),
            "maximum_absolute_difference":
                max_reproduction_difference,
        },
        "analysis_constraints": {
            "condition_labels_compared":
                False,
            "classifier_fitted":
                False,
            "model_performance_inspected":
                False,
            "feature_definitions_changed":
                False,
        },
        "outputs": {
            "trial_level_csv": str(
                trial_output
            ),
            "feature_summary_csv": str(
                feature_summary_output
            ),
        },
    }

    summary_output = (
        OUTPUT_DIR
        / "eeg_source_sensitivity_summary.json"
    )

    with summary_output.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 78)
    print("AUDIT RUN COMPLETE")
    print("=" * 78)

    print(
        "Rows scheduled:",
        len(
            audit_df
        ),
    )

    print(
        "Successful source pairs:",
        len(
            comparison_df
        ),
    )

    print(
        "Missing derivatives:",
        len(
            missing_derivative_df
        ),
    )

    print(
        "Failed comparisons:",
        len(
            fail_df
        ),
    )

    print()

    print(
        "V1 raw-feature reproduction:"
    )

    print(
        "  PASS:",
        reproduction_pass_count,
    )

    print(
        "  FAIL:",
        reproduction_fail_count,
    )

    print(
        "  Max absolute difference:",
        max_reproduction_difference,
    )

    if len(
        comparison_df
    ):

        print()

        print(
            "Decoded-signal comparison "
            "(available pairs):"
        )

        print(
            "  Median RMSE (uV):",
            float(
                comparison_df[
                    "signal_rmse_uv"
                ].median()
            ),
        )

        print(
            "  95th percentile RMSE (uV):",
            float(
                comparison_df[
                    "signal_rmse_uv"
                ].quantile(
                    0.95
                )
            ),
        )

        print(
            "  Median channel correlation:",
            float(
                comparison_df[
                    "channel_corr_median"
                ].median()
            ),
        )

        print()

        print(
            "Feature-source comparison:"
        )

        print(
            feature_summary_df[
                [
                    "feature",
                    "median_abs_diff_log10",
                    "p95_abs_diff_log10",
                    "max_abs_diff_log10",
                    "pearson_r",
                ]
            ].to_string(
                index=False
            )
        )

    if len(
        missing_derivative_df
    ):

        print()

        print(
            "Missing derivative rows:"
        )

        print(
            missing_derivative_df[
                [
                    "experiment",
                    "participant_id",
                    "session",
                    "stimulus",
                ]
            ].to_string(
                index=False
            )
        )

    if len(
        fail_df
    ):

        print()

        print(
            "FAILED COMPARISONS:"
        )

        print(
            fail_df[
                [
                    "experiment",
                    "participant_id",
                    "session",
                    "stimulus",
                    "failure_reason",
                ]
            ].to_string(
                index=False
            )
        )

    print()

    print(
        "Trial-level output:",
        trial_output,
    )

    print(
        "Feature summary:",
        feature_summary_output,
    )

    print(
        "JSON summary:",
        summary_output,
    )

    print()

    if (
        reproduction_fail_count
        > 0
    ):

        print(
            "AUDIT VALIDITY STATUS: FAIL"
        )

        print(
            "The standalone audit did not "
            "reproduce the frozen V1 EEG "
            "features. Do NOT interpret the "
            "derivative comparison yet."
        )

        sys.exit(2)

    if len(
        fail_df
    ) > 0:

        print(
            "AUDIT VALIDITY STATUS: "
            "INCOMPLETE"
        )

        print(
            "One or more available source "
            "comparisons failed. Review them "
            "before interpretation."
        )

        sys.exit(3)

    print(
        "AUDIT VALIDITY STATUS: PASS"
    )

    print(
        "Source differences may now be "
        "interpreted without using "
        "classification performance."
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print()
        print(
            "EEG SOURCE AUDIT FAILED"
        )
        print(
            f"{type(exc).__name__}: "
            f"{exc}"
        )

        sys.exit(1)