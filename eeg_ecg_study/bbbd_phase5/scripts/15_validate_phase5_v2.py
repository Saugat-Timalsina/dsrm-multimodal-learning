from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(r".")

V1_DIR = ROOT / "archive" / "phase5_v1_non_derivative"
V2_DIR = ROOT / "outputs" / "features_v2"
QC_DIR = ROOT / "outputs" / "qc_v2"
LOG_DIR = ROOT / "outputs" / "logs_v2"

CONFIG = (
    ROOT
    / "config"
    / "eeg_feature_extraction_v2.json"
)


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


PREDICTORS = (
    EEG_FEATURES
    + ECG_FEATURES
)


KEYS = [
    "participant_id",
    "experiment",
    "session",
    "condition",
    "trial",
]


def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def trial_number(value):

    digits = "".join(
        character
        for character in str(value)
        if character.isdigit()
    )

    if not digits:

        raise ValueError(
            f"Cannot parse trial: {value}"
        )

    return int(digits)


def check(
    condition,
    message,
    failures,
):

    if condition:

        print(
            f"PASS | {message}"
        )

    else:

        print(
            f"FAIL | {message}"
        )

        failures.append(
            message
        )


def validate_experiment(
    experiment,
    failures,
):

    print()

    print(
        "=" * 72
    )

    print(
        f"EXPERIMENT {experiment} "
        "— V2 INDEPENDENT QC"
    )

    print(
        "=" * 72
    )


    v1_path = (
        V1_DIR
        / f"exp{experiment}_features.csv"
    )

    v2_path = (
        V2_DIR
        / f"exp{experiment}_features_v2.csv"
    )

    qc_path = (
        QC_DIR
        / (
            f"exp{experiment}_"
            "feature_extraction_v2_qc.csv"
        )
    )


    check(
        v1_path.exists(),
        "V1 archive table exists",
        failures,
    )

    check(
        v2_path.exists(),
        "V2 feature table exists",
        failures,
    )

    check(
        qc_path.exists(),
        "V2 extraction QC table exists",
        failures,
    )


    if not (
        v1_path.exists()
        and v2_path.exists()
        and qc_path.exists()
    ):

        return None


    v1 = pd.read_csv(
        v1_path
    )

    v2 = pd.read_csv(
        v2_path
    )

    qc = pd.read_csv(
        qc_path
    )


    expected_rows = {
        2: 250,
        3: 214,
    }[
        experiment
    ]


    expected_participants = {
        2: 25,
        3: 18,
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


    check(
        len(v2)
        == expected_rows,
        (
            f"row count = "
            f"{expected_rows}"
        ),
        failures,
    )


    check(
        v2[
            "participant_id"
        ].nunique()
        == expected_participants,
        (
            f"participant count = "
            f"{expected_participants}"
        ),
        failures,
    )


    condition_counts = (
        v2[
            "condition"
        ]
        .value_counts()
        .to_dict()
    )


    check(
        condition_counts
        == expected_conditions,
        (
            "condition counts = "
            f"{expected_conditions}"
        ),
        failures,
    )


    duplicate_count = int(
        v2.duplicated(
            subset=KEYS
        ).sum()
    )


    check(
        duplicate_count == 0,
        "no duplicate observation keys",
        failures,
    )


    missing_predictors = [

        column

        for column
        in PREDICTORS

        if column
        not in v2.columns

    ]


    check(
        len(
            missing_predictors
        ) == 0,
        "all 15 frozen predictors present",
        failures,
    )


    if not missing_predictors:

        predictor_matrix = (
            v2[
                PREDICTORS
            ]
            .to_numpy(
                dtype=float
            )
        )


        check(
            np.isfinite(
                predictor_matrix
            ).all(),
            "all 15 predictors finite",
            failures,
        )


    # --------------------------------------------------
    # Extraction QC table
    # --------------------------------------------------

    check(
        len(qc)
        == expected_rows,
        (
            f"QC row count = "
            f"{expected_rows}"
        ),
        failures,
    )


    if "status" in qc.columns:

        check(
            (
                qc[
                    "status"
                ]
                == "PASS"
            ).all(),
            (
                "every retained V2 EEG "
                "extraction row PASS"
            ),
            failures,
        )


    if (
        "derivative_exists"
        in qc.columns
    ):

        check(
            qc[
                "derivative_exists"
            ]
            .astype(bool)
            .all(),
            (
                "derivative EEG exists "
                "for every retained row"
            ),
            failures,
        )


    if (
        "derivative_eeg_path"
        in qc.columns
    ):

        paths_are_derivative = (
            qc[
                "derivative_eeg_path"
            ]
            .astype(str)
            .str.contains(
                r"\\derivatives\\",
                regex=True,
            )
        )


        check(
            paths_are_derivative.all(),
            (
                "every EEG source path is "
                "from derivatives directory"
            ),
            failures,
        )


        names_are_derivative = (
            qc[
                "derivative_eeg_path"
            ]
            .astype(str)
            .str.endswith(
                "_desc-eeg.bdf"
            )
        )


        check(
            names_are_derivative.all(),
            (
                "every EEG filename is a "
                "derivative desc-eeg BDF"
            ),
            failures,
        )


    if (
        "sfreq_hz"
        in qc.columns
    ):

        check(
            np.allclose(
                qc[
                    "sfreq_hz"
                ].to_numpy(
                    dtype=float
                ),
                128.0,
                rtol=0.0,
                atol=1e-12,
            ),
            (
                "all retained derivative "
                "EEG files read at 128 Hz"
            ),
            failures,
        )


    if (
        "n_channels"
        in qc.columns
    ):

        check(
            (
                qc[
                    "n_channels"
                ]
                == 64
            ).all(),
            (
                "all retained EEG files "
                "contain 64 channels"
            ),
            failures,
        )


    if (
        "n_window_samples"
        in qc.columns
    ):

        check(
            (
                qc[
                    "n_window_samples"
                ]
                == 15360
            ).all(),
            (
                "all EEG windows contain "
                "15,360 samples"
            ),
            failures,
        )


    # --------------------------------------------------
    # Compare V1 and V2 observation sets
    # --------------------------------------------------

    v1_keys = set(
        map(
            tuple,
            v1[
                KEYS
            ]
            .astype(str)
            .to_numpy(),
        )
    )


    v2_keys = set(
        map(
            tuple,
            v2[
                KEYS
            ]
            .astype(str)
            .to_numpy(),
        )
    )


    if experiment == 2:

        check(
            v1_keys
            == v2_keys,
            (
                "Exp2 V2 observation set "
                "exactly matches V1"
            ),
            failures,
        )


    else:

        v1_key_series = (
            v1[
                KEYS
            ]
            .astype(str)
            .apply(
                tuple,
                axis=1,
            )
        )


        removed = (
            v1.loc[
                ~v1_key_series.isin(
                    v2_keys
                )
            ]
            .copy()
        )


        check(
            len(
                removed
            ) == 2,
            (
                "exactly two Experiment 3 "
                "rows removed"
            ),
            failures,
        )


        if len(
            removed
        ) == 2:

            removed_trial_numbers = (
                removed[
                    "trial"
                ]
                .map(
                    trial_number
                )
                .tolist()
            )


            correct_removed_rows = (

                set(
                    removed[
                        "participant_id"
                    ]
                )
                == {
                    "sub-17"
                }

                and set(
                    removed[
                        "session"
                    ]
                )
                == {
                    "ses-01",
                    "ses-02",
                }

                and set(
                    removed[
                        "condition"
                    ]
                )
                == {
                    "Attend",
                    "Distract",
                }

                and all(
                    number == 2
                    for number
                    in removed_trial_numbers
                )

            )


            check(
                correct_removed_rows,
                (
                    "removed rows are exactly "
                    "sub-17 Stim-02 in both "
                    "conditions"
                ),
                failures,
            )


        sub17 = (
            v2[
                v2[
                    "participant_id"
                ]
                == "sub-17"
            ]
            .copy()
        )


        check(
            len(
                sub17
            ) == 10,
            (
                "Exp3 sub-17 retains "
                "exactly 10 rows"
            ),
            failures,
        )


        sub17_conditions = (
            sub17[
                "condition"
            ]
            .value_counts()
            .to_dict()
        )


        check(
            sub17_conditions
            == {
                "Attend": 5,
                "Distract": 5,
            },
            (
                "Exp3 sub-17 remains "
                "condition-balanced 5/5"
            ),
            failures,
        )


        sub17_trial_numbers = (
            sub17[
                "trial"
            ]
            .map(
                trial_number
            )
        )


        check(
            not any(
                sub17_trial_numbers
                == 2
            ),
            (
                "Exp3 sub-17 contains "
                "no Stim-02 rows"
            ),
            failures,
        )


        other_counts = (
            v2[
                v2[
                    "participant_id"
                ]
                != "sub-17"
            ]
            .groupby(
                "participant_id"
            )
            .size()
        )


        check(
            (
                other_counts
                == 12
            ).all(),
            (
                "all other Exp3 "
                "participants retain 12 rows"
            ),
            failures,
        )


    # --------------------------------------------------
    # ECG carry-forward validation
    # --------------------------------------------------

    merged = v2.merge(
        v1[
            KEYS
            + ECG_FEATURES
        ],
        on=KEYS,
        how="left",
        suffixes=(
            "_v2",
            "_v1",
        ),
        validate="one_to_one",
    )


    check(
        len(
            merged
        )
        == len(
            v2
        ),
        (
            "all retained V2 rows match "
            "exactly one V1 ECG row"
        ),
        failures,
    )


    for feature in ECG_FEATURES:

        v2_values = (
            merged[
                f"{feature}_v2"
            ]
            .to_numpy(
                dtype=float
            )
        )


        v1_values = (
            merged[
                f"{feature}_v1"
            ]
            .to_numpy(
                dtype=float
            )
        )


        numerically_equal = (
            np.allclose(
                v2_values,
                v1_values,
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
            )
        )


        absolute_differences = (
            np.abs(
                v2_values
                - v1_values
            )
        )


        max_abs_difference = float(
            np.nanmax(
                absolute_differences
            )
        )


        check(
            numerically_equal,
            (
                f"{feature} numerically "
                "unchanged from V1 "
                "(atol=1e-12; "
                "max abs diff="
                f"{max_abs_difference:.3e})"
            ),
            failures,
        )


    # --------------------------------------------------
    # Window metadata carry-forward validation
    # --------------------------------------------------

    metadata_check_columns = [
        "window_start_s",
        "window_end_s",
        "common_duration_s",
    ]


    available_metadata = [

        column

        for column
        in metadata_check_columns

        if (
            column in v1.columns
            and column in v2.columns
        )

    ]


    if available_metadata:

        metadata_merge = v2.merge(
            v1[
                KEYS
                + available_metadata
            ],
            on=KEYS,
            how="left",
            suffixes=(
                "_v2",
                "_v1",
            ),
            validate="one_to_one",
        )


        for column in available_metadata:

            v2_values = (
                metadata_merge[
                    f"{column}_v2"
                ]
                .to_numpy(
                    dtype=float
                )
            )


            v1_values = (
                metadata_merge[
                    f"{column}_v1"
                ]
                .to_numpy(
                    dtype=float
                )
            )


            unchanged = (
                np.allclose(
                    v2_values,
                    v1_values,
                    rtol=0.0,
                    atol=1e-12,
                    equal_nan=True,
                )
            )


            check(
                unchanged,
                (
                    f"{column} "
                    "unchanged from V1"
                ),
                failures,
            )


    digest = sha256(
        v2_path
    )


    print()

    print(
        f"SHA-256 Exp{experiment}: "
        f"{digest}"
    )


    return {

        "experiment":
            experiment,

        "rows":
            len(
                v2
            ),

        "participants":
            int(
                v2[
                    "participant_id"
                ]
                .nunique()
            ),

        "condition_counts":
            condition_counts,

        "sha256":
            digest,

    }


def main():

    failures = []


    print(
        "=" * 72
    )

    print(
        "PHASE 5 V2 — "
        "INDEPENDENT FREEZE-CANDIDATE QC"
    )

    print(
        "=" * 72
    )


    results = []


    for experiment in [
        2,
        3,
    ]:

        result = (
            validate_experiment(
                experiment,
                failures,
            )
        )


        if result is not None:

            results.append(
                result
            )


    # --------------------------------------------------
    # Config checks
    # --------------------------------------------------

    print()

    print(
        "=" * 72
    )

    print(
        "CONFIG / AMENDMENT CHECKS"
    )

    print(
        "=" * 72
    )


    check(
        CONFIG.exists(),
        "V2 EEG extraction config exists",
        failures,
    )


    if CONFIG.exists():

        with CONFIG.open(
            "r",
            encoding="utf-8",
        ) as file:

            config = json.load(
                file
            )


        check(
            config.get(
                "eeg_source"
            )
            == (
                "released derivative "
                "EEG BDF"
            ),
            (
                "config freezes "
                "derivative EEG source"
            ),
            failures,
        )


        check(
            config.get(
                "bands_hz"
            )
            == {
                "theta": [
                    4.0,
                    8.0,
                ],
                "alpha": [
                    8.0,
                    13.0,
                ],
                "beta": [
                    13.0,
                    30.0,
                ],
            },
            (
                "config contains frozen "
                "4-8 / 8-13 / 13-30 Hz "
                "bands"
            ),
            failures,
        )


        check(
            config.get(
                "band_boundary_rule"
            )
            == (
                "inclusive complete "
                "interval"
            ),
            (
                "config records complete "
                "inclusive band integration"
            ),
            failures,
        )


        check(
            config.get(
                "normalization_applied"
            )
            is False,
            (
                "no normalization applied "
                "during feature extraction"
            ),
            failures,
        )


        check(
            config.get(
                "model_training_performed"
            )
            is False,
            (
                "no model training performed "
                "during V2 extraction"
            ),
            failures,
        )


    # --------------------------------------------------
    # Exclusion log
    # --------------------------------------------------

    exclusion_path = (
        QC_DIR
        / "phase5_v2_exclusions.csv"
    )


    check(
        exclusion_path.exists(),
        "V2 exclusion log exists",
        failures,
    )


    if exclusion_path.exists():

        exclusions = (
            pd.read_csv(
                exclusion_path
            )
        )


        check(
            len(
                exclusions
            ) == 2,
            (
                "exclusion log contains "
                "exactly two rows"
            ),
            failures,
        )


        if len(
            exclusions
        ) == 2:

            correct_exclusion_log = (

                set(
                    exclusions[
                        "participant_id"
                    ]
                )
                == {
                    "sub-17"
                }

                and set(
                    exclusions[
                        "session"
                    ]
                )
                == {
                    "ses-01",
                    "ses-02",
                }

                and set(
                    exclusions[
                        "condition"
                    ]
                )
                == {
                    "Attend",
                    "Distract",
                }

            )


            check(
                correct_exclusion_log,
                (
                    "exclusion log documents "
                    "matched sub-17 pair"
                ),
                failures,
            )


    # --------------------------------------------------
    # Final report
    # --------------------------------------------------

    status = (
        "PASS"
        if not failures
        else "FAIL"
    )


    report = {

        "phase":
            "Phase 5 V2",

        "step":
            (
                "Independent "
                "freeze-candidate QC"
            ),

        "status":
            status,

        "experiments":
            results,

        "failure_count":
            len(
                failures
            ),

        "failures":
            failures,

        "ecg_carryforward_tolerance":
            1e-12,

        "normalization_performed":
            False,

        "model_training_performed":
            False,

        "performance_inspected":
            False,

    }


    output_path = (
        LOG_DIR
        / "phase5_v2_independent_qc.json"
    )


    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
        )


    print()

    print(
        "=" * 72
    )


    if failures:

        print(
            "PHASE 5 V2 QC STATUS: FAIL"
        )

        print()

        print(
            "Failures:"
        )


        for failure in failures:

            print(
                f" - {failure}"
            )


        print()

        print(
            "DO NOT FREEZE V2."
        )


        sys.exit(
            1
        )


    else:

        print(
            "PHASE 5 V2 QC STATUS: PASS"
        )

        print(
            "Feature tables are eligible "
            "for final V2 freeze review."
        )

        print(
            "No model performance was used "
            "in this QC."
        )


    print()

    print(
        "QC report:",
        output_path,
    )


if __name__ == "__main__":

    main()