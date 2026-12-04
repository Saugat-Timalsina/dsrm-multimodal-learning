"""
Phase 5 V2 feature-table builder.

Changes from V1
---------------
1. EEG source = released derivative EEG BDF.
2. EEG bands integrate the complete frozen intervals:
      theta 4-8 Hz
      alpha 8-13 Hz
      beta 13-30 Hz
3. Exp3 sub-17 Stim-02 is excluded in BOTH sessions because the
   ses-02 derivative EEG is missing.
4. Existing validated ECG features are carried forward unchanged
   from V1 for retained rows.
5. No normalization or model fitting occurs.
"""

from pathlib import Path
import hashlib
import json
import math

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch


ROOT = Path(r".")

EXP_ROOTS = {
    2: Path(r"../data/experiment2"),
    3: Path(r"../data/experiment3"),
}

V1 = ROOT / "archive" / "phase5_v1_non_derivative"

OUT_FEATURES = ROOT / "outputs" / "features_v2"
OUT_QC = ROOT / "outputs" / "qc_v2"
OUT_LOGS = ROOT / "outputs" / "logs_v2"
CONFIG = ROOT / "config"

for directory in [
    OUT_FEATURES,
    OUT_QC,
    OUT_LOGS,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


WINDOW_SECONDS = 120.0
EXPECTED_SFREQ = 128.0

NPERSEG = 512
NOVERLAP = 256
NFFT = 512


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
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}


EEG_FEATURES = [
    f"eeg_{band}_{region}_log10_power"
    for band in ["theta", "alpha", "beta"]
    for region in [
        "frontal",
        "central",
        "parietal",
        "occipital",
    ]
]

ECG_FEATURES = [
    "mean_hr",
    "rmssd",
    "sdnn",
]


METADATA_COLUMNS = [
    "participant_id",
    "experiment",
    "session",
    "condition",
    "trial",
    "window_start_s",
    "window_end_s",
    "common_duration_s",
    "feature_qc_status",
]


def sha256(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def parse_stimulus(
    trial_value,
) -> str:

    digits = "".join(
        character
        for character
        in str(trial_value)
        if character.isdigit()
    )

    if not digits:
        raise ValueError(
            f"Unable to parse trial: "
            f"{trial_value}"
        )

    return (
        f"stim{int(digits):02d}"
    )


def derivative_path(
    experiment: int,
    participant: str,
    session: str,
    stimulus: str,
) -> Path:

    root = EXP_ROOTS[
        experiment
    ]

    filename = (
        f"{participant}_"
        f"{session}_"
        f"task-{stimulus}_"
        f"desc-eeg.bdf"
    )

    return (
        root
        / "derivatives"
        / participant
        / session
        / "eeg"
        / filename
    )


def extract_window(
    raw,
    start_s: float,
    end_s: float,
):

    sfreq = float(
        raw.info["sfreq"]
    )

    start_index = int(
        np.ceil(
            start_s
            * sfreq
        )
    )

    end_index = int(
        np.ceil(
            end_s
            * sfreq
        )
    )

    expected_samples = int(
        round(
            WINDOW_SECONDS
            * sfreq
        )
    )

    if end_index > raw.n_times:

        raise RuntimeError(
            "Window exceeds EEG file."
        )

    data = raw.get_data(
        start=start_index,
        stop=end_index,
    )

    if (
        data.shape[1]
        != expected_samples
    ):

        raise RuntimeError(
            "Unexpected 120-second "
            f"window length: "
            f"{data.shape[1]}"
        )

    return data


def compute_features(
    data,
    ch_names,
    sfreq,
):

    if not math.isclose(
        sfreq,
        EXPECTED_SFREQ,
        abs_tol=1e-9,
        rel_tol=0.0,
    ):

        raise RuntimeError(
            f"Unexpected sampling "
            f"rate: {sfreq}"
        )

    if data.shape[0] != 64:

        raise RuntimeError(
            f"Expected 64 channels, "
            f"found {data.shape[0]}"
        )

    channel_index = {
        name: index
        for index, name
        in enumerate(ch_names)
    }

    required = {
        channel
        for channels
        in REGIONS.values()
        for channel
        in channels
    }

    missing = sorted(
        required
        - set(ch_names)
    )

    if missing:

        raise RuntimeError(
            "Missing required EEG "
            f"channels: {missing}"
        )

    frequencies, psd = welch(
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
    ) in BANDS.items():

        # V2 CORRECTION:
        # integrate the complete
        # prespecified band interval.
        mask = (
            (frequencies >= low_hz)
            &
            (frequencies <= high_hz)
        )

        selected_freqs = (
            frequencies[
                mask
            ]
        )

        selected_psd = (
            psd[
                :,
                mask
            ]
        )

        band_power = np.trapezoid(
            selected_psd,
            x=selected_freqs,
            axis=-1,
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

        for (
            region_name,
            channels,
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

            feature_name = (
                f"eeg_{band_name}_"
                f"{region_name}_"
                "log10_power"
            )

            features[
                feature_name
            ] = value

    return features


def load_v1(
    experiment: int,
) -> pd.DataFrame:

    path = (
        V1
        / f"exp{experiment}_features.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Missing V1 table: {path}"
        )

    dataframe = pd.read_csv(
        path
    )

    return dataframe


def prepare_v2_rows(
    dataframe: pd.DataFrame,
    experiment: int,
):

    working = dataframe.copy()

    exclusions = []

    if experiment == 3:

        trial_digits = (
            working[
                "trial"
            ]
            .astype(str)
            .str.extract(
                r"(\d+)"
            )[0]
            .astype(int)
        )

        exclude_mask = (
            (
                working[
                    "participant_id"
                ]
                ==
                "sub-17"
            )
            &
            (
                trial_digits
                ==
                2
            )
        )

        excluded = (
            working[
                exclude_mask
            ]
            .copy()
        )

        if len(
            excluded
        ) != 2:

            raise RuntimeError(
                "Expected exactly 2 "
                "sub-17 Stim-02 rows "
                "for paired exclusion; "
                f"found {len(excluded)}"
            )

        expected_sessions = {
            "ses-01",
            "ses-02",
        }

        if (
            set(
                excluded[
                    "session"
                ]
            )
            != expected_sessions
        ):

            raise RuntimeError(
                "Paired exclusion does "
                "not contain ses-01 and "
                "ses-02."
            )

        expected_conditions = {
            "Attend",
            "Distract",
        }

        if (
            set(
                excluded[
                    "condition"
                ]
            )
            != expected_conditions
        ):

            raise RuntimeError(
                "Paired exclusion does "
                "not contain both "
                "conditions."
            )

        for _, row in (
            excluded.iterrows()
        ):

            exclusions.append(
                {
                    "experiment": 3,
                    "participant_id":
                        row[
                            "participant_id"
                        ],
                    "session":
                        row[
                            "session"
                        ],
                    "condition":
                        row[
                            "condition"
                        ],
                    "trial":
                        row[
                            "trial"
                        ],
                    "reason":
                        (
                            "Matched stimulus-pair "
                            "exclusion because "
                            "sub-17 ses-02 Stim-02 "
                            "derivative EEG is "
                            "missing."
                        ),
                }
            )

        working = (
            working[
                ~exclude_mask
            ]
            .copy()
        )

    return (
        working,
        exclusions,
    )


def build_experiment(
    experiment: int,
):

    source = load_v1(
        experiment
    )

    expected_v1_rows = {
        2: 250,
        3: 216,
    }[
        experiment
    ]

    if len(source) != expected_v1_rows:

        raise RuntimeError(
            f"Experiment {experiment}: "
            f"expected {expected_v1_rows} "
            f"V1 rows, found "
            f"{len(source)}."
        )

    retained, exclusions = (
        prepare_v2_rows(
            source,
            experiment,
        )
    )

    expected_v2_rows = {
        2: 250,
        3: 214,
    }[
        experiment
    ]

    if len(retained) != expected_v2_rows:

        raise RuntimeError(
            f"Experiment {experiment}: "
            f"expected {expected_v2_rows} "
            f"V2 rows, found "
            f"{len(retained)}."
        )

    output_rows = []
    qc_rows = []

    print()
    print("=" * 72)
    print(
        f"BUILDING EXPERIMENT "
        f"{experiment} V2"
    )
    print("=" * 72)

    for counter, (
        _
        ,
        row
    ) in enumerate(
        retained.iterrows(),
        start=1,
    ):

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

        condition = str(
            row[
                "condition"
            ]
        )

        trial = str(
            row[
                "trial"
            ]
        )

        stimulus = (
            parse_stimulus(
                trial
            )
        )

        eeg_path = (
            derivative_path(
                experiment,
                participant,
                session,
                stimulus,
            )
        )

        print(
            f"[{counter:03d}/"
            f"{len(retained):03d}] "
            f"Exp{experiment} | "
            f"{participant} | "
            f"{session} | "
            f"{stimulus}"
        )

        qc = {
            "participant_id":
                participant,
            "experiment":
                experiment,
            "session":
                session,
            "condition":
                condition,
            "trial":
                trial,
            "derivative_eeg_path":
                str(eeg_path),
            "derivative_exists":
                eeg_path.exists(),
            "status":
                "PENDING",
            "failure_reason":
                "",
        }

        try:

            if not eeg_path.exists():

                raise FileNotFoundError(
                    f"Derivative EEG "
                    f"missing: {eeg_path}"
                )

            raw = (
                mne.io.read_raw_bdf(
                    eeg_path,
                    preload=False,
                    verbose="ERROR",
                )
            )

            sfreq = float(
                raw.info[
                    "sfreq"
                ]
            )

            if len(
                raw.ch_names
            ) != 64:

                raise RuntimeError(
                    f"Expected 64 EEG "
                    f"channels; found "
                    f"{len(raw.ch_names)}"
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

            if not math.isclose(
                end_s - start_s,
                WINDOW_SECONDS,
                abs_tol=1e-8,
                rel_tol=0.0,
            ):

                raise RuntimeError(
                    "Stored V1 window is "
                    "not 120 seconds."
                )

            eeg_window = (
                extract_window(
                    raw,
                    start_s,
                    end_s,
                )
            )

            eeg_features = (
                compute_features(
                    eeg_window,
                    list(
                        raw.ch_names
                    ),
                    sfreq,
                )
            )

            output = {
                column:
                    row[
                        column
                    ]
                for column
                in METADATA_COLUMNS
            }

            output[
                "feature_qc_status"
            ] = "PASS"

            for feature in EEG_FEATURES:

                output[
                    feature
                ] = (
                    eeg_features[
                        feature
                    ]
                )

            # The Phase 5 amendment affects
            # EEG only. These three ECG
            # features were already validated
            # and are carried forward exactly
            # for retained rows.
            for feature in ECG_FEATURES:

                value = float(
                    row[
                        feature
                    ]
                )

                if not np.isfinite(
                    value
                ):

                    raise RuntimeError(
                        f"Non-finite ECG "
                        f"feature: {feature}"
                    )

                output[
                    feature
                ] = value

            predictor_values = np.array(
                [
                    output[
                        feature
                    ]
                    for feature
                    in (
                        EEG_FEATURES
                        +
                        ECG_FEATURES
                    )
                ],
                dtype=float,
            )

            if not np.isfinite(
                predictor_values
            ).all():

                raise RuntimeError(
                    "Non-finite V2 "
                    "predictor detected."
                )

            qc.update(
                {
                    "status":
                        "PASS",
                    "sfreq_hz":
                        sfreq,
                    "n_channels":
                        len(
                            raw.ch_names
                        ),
                    "n_window_samples":
                        eeg_window.shape[1],
                }
            )

            output_rows.append(
                output
            )

        except Exception as exc:

            qc[
                "status"
            ] = "FAIL"

            qc[
                "failure_reason"
            ] = (
                f"{type(exc).__name__}: "
                f"{exc}"
            )

        qc_rows.append(
            qc
        )

    feature_df = pd.DataFrame(
        output_rows
    )

    qc_df = pd.DataFrame(
        qc_rows
    )

    return (
        feature_df,
        qc_df,
        exclusions,
    )


def validate_final(
    dataframe: pd.DataFrame,
    experiment: int,
):

    expected_rows = {
        2: 250,
        3: 214,
    }[
        experiment
    ]

    expected_conditions = {
        2: {
            "Attend": 125,
            "Distract": 125,
        },
        3: {
            "Attend": 107,
            "Distract": 107,
        },
    }[
        experiment
    ]

    expected_participants = {
        2: 25,
        3: 18,
    }[
        experiment
    ]

    if len(dataframe) != expected_rows:

        raise RuntimeError(
            f"Final Exp{experiment} "
            f"row count mismatch."
        )

    condition_counts = (
        dataframe[
            "condition"
        ]
        .value_counts()
        .to_dict()
    )

    if (
        condition_counts
        != expected_conditions
    ):

        raise RuntimeError(
            f"Exp{experiment} "
            "condition-count mismatch: "
            f"{condition_counts}"
        )

    participant_count = (
        dataframe[
            "participant_id"
        ]
        .nunique()
    )

    if (
        participant_count
        != expected_participants
    ):

        raise RuntimeError(
            f"Exp{experiment} "
            "participant-count mismatch."
        )

    duplicate_count = int(
        dataframe.duplicated(
            subset=[
                "participant_id",
                "session",
                "trial",
            ]
        ).sum()
    )

    if duplicate_count != 0:

        raise RuntimeError(
            f"Exp{experiment}: "
            "duplicate trial keys "
            f"found: {duplicate_count}"
        )

    predictors = (
        EEG_FEATURES
        +
        ECG_FEATURES
    )

    predictor_matrix = (
        dataframe[
            predictors
        ]
        .to_numpy(
            dtype=float
        )
    )

    if not np.isfinite(
        predictor_matrix
    ).all():

        raise RuntimeError(
            f"Exp{experiment}: "
            "non-finite predictors."
        )

    participant_rows = (
        dataframe[
            "participant_id"
        ]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    if experiment == 2:

        if set(
            participant_rows.values()
        ) != {10}:

            raise RuntimeError(
                "Exp2 participants must "
                "all have 10 rows."
            )

    if experiment == 3:

        if (
            participant_rows.get(
                "sub-17"
            )
            != 10
        ):

            raise RuntimeError(
                "Exp3 sub-17 should "
                "have exactly 10 rows."
            )

        others = {
            participant:
                row_count
            for (
                participant,
                row_count
            )
            in participant_rows.items()
            if participant
            != "sub-17"
        }

        if set(
            others.values()
        ) != {12}:

            raise RuntimeError(
                "All other Exp3 "
                "participants must "
                "have 12 rows."
            )

    return {
        "rows":
            len(dataframe),
        "participants":
            participant_count,
        "condition_counts":
            condition_counts,
        "duplicate_trial_keys":
            duplicate_count,
        "all_predictors_finite":
            True,
        "participant_row_counts":
            participant_rows,
    }


def main():

    all_exclusions = []

    summaries = {}

    for experiment in [
        2,
        3,
    ]:

        (
            feature_df,
            qc_df,
            exclusions,
        ) = build_experiment(
            experiment
        )

        failures = qc_df[
            qc_df[
                "status"
            ]
            !=
            "PASS"
        ]

        if len(failures):

            print()
            print(
                f"EXP{experiment} "
                "V2 BUILD FAILED"
            )

            print(
                failures[
                    [
                        "participant_id",
                        "session",
                        "trial",
                        "failure_reason",
                    ]
                ].to_string(
                    index=False
                )
            )

            raise RuntimeError(
                f"Experiment {experiment} "
                f"contains "
                f"{len(failures)} "
                "failed V2 rows."
            )

        validation = (
            validate_final(
                feature_df,
                experiment,
            )
        )

        feature_path = (
            OUT_FEATURES
            /
            f"exp{experiment}_features_v2.csv"
        )

        qc_path = (
            OUT_QC
            /
            f"exp{experiment}_feature_extraction_v2_qc.csv"
        )

        feature_df.to_csv(
            feature_path,
            index=False,
        )

        qc_df.to_csv(
            qc_path,
            index=False,
        )

        file_hash = sha256(
            feature_path
        )

        summaries[
            str(experiment)
        ] = {
            "validation":
                validation,
            "feature_csv":
                str(
                    feature_path
                ),
            "feature_sha256":
                file_hash,
            "qc_csv":
                str(
                    qc_path
                ),
        }

        all_exclusions.extend(
            exclusions
        )

        print()
        print(
            f"Experiment {experiment}: "
            "STRUCTURAL QC PASS"
        )

        print(
            "Rows:",
            validation[
                "rows"
            ],
        )

        print(
            "Participants:",
            validation[
                "participants"
            ],
        )

        print(
            "Conditions:",
            validation[
                "condition_counts"
            ],
        )

        print(
            "SHA-256:",
            file_hash,
        )

    exclusion_df = pd.DataFrame(
        all_exclusions
    )

    exclusion_path = (
        OUT_QC
        /
        "phase5_v2_exclusions.csv"
    )

    exclusion_df.to_csv(
        exclusion_path,
        index=False,
    )

    config = {
        "phase":
            "Phase 5 V2",
        "status":
            "PENDING FINAL REVIEW",
        "eeg_source":
            "released derivative EEG BDF",
        "window_seconds":
            120,
        "sfreq_hz":
            128,
        "welch": {
            "window":
                "hann",
            "nperseg":
                512,
            "noverlap":
                256,
            "nfft":
                512,
            "frequency_resolution_hz":
                0.25,
        },
        "bands_hz": {
            "theta":
                [4.0, 8.0],
            "alpha":
                [8.0, 13.0],
            "beta":
                [13.0, 30.0],
        },
        "band_boundary_rule":
            "inclusive complete interval",
        "feature_order":
            (
                "channel-level absolute "
                "band power -> log10 -> "
                "regional arithmetic mean"
            ),
        "ecg_features":
            ECG_FEATURES,
        "ecg_v2_rule":
            (
                "Carry forward previously "
                "validated V1 ECG values "
                "for retained rows."
            ),
        "experiment3_exclusion":
            (
                "sub-17 Stim-02 excluded "
                "from both ses-01 and "
                "ses-02."
            ),
        "normalization_applied":
            False,
        "model_training_performed":
            False,
    }

    config_path = (
        CONFIG
        /
        "eeg_feature_extraction_v2.json"
    )

    with config_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            config,
            file,
            indent=2,
        )

    summary = {
        "phase":
            "Phase 5 V2",
        "status":
            (
                "FEATURE EXTRACTION "
                "COMPLETE — "
                "PENDING FINAL REVIEW"
            ),
        "experiments":
            summaries,
        "exclusion_csv":
            str(
                exclusion_path
            ),
        "config":
            str(
                config_path
            ),
        "normalization_applied":
            False,
        "model_training_performed":
            False,
        "condition_feature_distribution_analysis_performed":
            False,
        "performance_metrics_computed":
            False,
    }

    summary_path = (
        OUT_LOGS
        /
        "phase5_v2_feature_extraction_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    print()
    print("=" * 72)
    print(
        "PHASE 5 V2 FEATURE "
        "EXTRACTION COMPLETE"
    )
    print("=" * 72)

    print(
        "Exp2 rows: 250"
    )

    print(
        "Exp3 rows: 214"
    )

    print(
        "Exp3 paired exclusion: "
        "sub-17 Stim-02 "
        "(both conditions)"
    )

    print(
        "EEG source: "
        "released derivative EEG"
    )

    print(
        "Band integration: "
        "complete inclusive intervals"
    )

    print(
        "No normalization performed."
    )

    print(
        "No model training performed."
    )

    print()
    print(
        "Summary:",
        summary_path,
    )


if __name__ == "__main__":

    main()