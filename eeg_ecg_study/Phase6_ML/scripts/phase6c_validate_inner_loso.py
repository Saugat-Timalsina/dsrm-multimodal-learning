from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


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

ECG_FEATURES = [
    "mean_hr",
    "rmssd",
    "sdnn",
]

FUSED_FEATURES = EEG_FEATURES + ECG_FEATURES

MODALITIES = {
    "EEG": EEG_FEATURES,
    "ECG": ECG_FEATURES,
    "EEG+ECG": FUSED_FEATURES,
}

EXPECTED_OUTER_FOLDS = {
    2: 25,
    3: 18,
}

EXPECTED_INNER_FOLDS = {
    2: 24,
    3: 17,
}

MODEL_PREPROCESSING = {
    "SVM": {"standardize": True},
    "Random Forest": {"standardize": False},
    "kNN": {"standardize": True},
}


SVM_GRID = [
    {"C": c, "gamma": gamma}
    for c in [0.1, 1, 10, 100]
    for gamma in ["scale", 0.01, 0.1]
]

RF_GRID = [
    {
        "max_depth": depth,
        "min_samples_leaf": leaf,
    }
    for depth in [None, 5, 10]
    for leaf in [1, 2, 4]
]

KNN_GRID = [
    {
        "n_neighbors": k,
        "weights": weights,
    }
    for k in [3, 5, 7, 9, 11]
    for weights in ["uniform", "distance"]
]

GRIDS = {
    "SVM": SVM_GRID,
    "Random Forest": RF_GRID,
    "kNN": KNN_GRID,
}


def add_check(
    checks,
    number,
    name,
    passed,
    details,
):
    checks.append(
        {
            "number": number,
            "name": name,
            "status": (
                "PASS"
                if passed
                else "FAIL"
            ),
            "details": details,
        }
    )


def select_configuration(score_records):
    """
    Frozen selection rule:

    1. Highest mean inner balanced accuracy.
    2. If tied, highest mean inner macro-F1.
    3. If still tied, first configuration
       in the frozen grid order.
    """

    if not score_records:
        raise ValueError(
            "score_records must not be empty"
        )

    return max(
        score_records,
        key=lambda r: (
            float(
                r["mean_balanced_accuracy"]
            ),
            float(
                r["mean_macro_f1"]
            ),
            -int(
                r["grid_index"]
            ),
        ),
    )


def tie_break_unit_tests():

    results = {}

    # Balanced accuracy must be primary.
    case_ba = [
        {
            "grid_index": 0,
            "mean_balanced_accuracy": 0.60,
            "mean_macro_f1": 0.90,
        },
        {
            "grid_index": 1,
            "mean_balanced_accuracy": 0.61,
            "mean_macro_f1": 0.10,
        },
    ]

    results[
        "balanced_accuracy_primary"
    ] = (
        select_configuration(
            case_ba
        )["grid_index"] == 1
    )

    # If balanced accuracy ties,
    # macro-F1 must decide.
    case_f1 = [
        {
            "grid_index": 0,
            "mean_balanced_accuracy": 0.60,
            "mean_macro_f1": 0.55,
        },
        {
            "grid_index": 1,
            "mean_balanced_accuracy": 0.60,
            "mean_macro_f1": 0.56,
        },
    ]

    results[
        "macro_f1_second"
    ] = (
        select_configuration(
            case_f1
        )["grid_index"] == 1
    )

    # If both metrics tie,
    # first frozen-grid configuration wins.
    case_order = [
        {
            "grid_index": 0,
            "mean_balanced_accuracy": 0.60,
            "mean_macro_f1": 0.56,
        },
        {
            "grid_index": 1,
            "mean_balanced_accuracy": 0.60,
            "mean_macro_f1": 0.56,
        },
    ]

    results[
        "grid_order_third"
    ] = (
        select_configuration(
            case_order
        )["grid_index"] == 0
    )

    # Verify exact-tie behavior
    # for every model grid.
    for model_name, grid in GRIDS.items():

        records = [
            {
                "grid_index": i,
                "mean_balanced_accuracy": 0.50,
                "mean_macro_f1": 0.50,
            }
            for i in range(len(grid))
        ]

        results[
            f"{model_name}_exact_tie_first_config"
        ] = (
            select_configuration(
                records
            )["grid_index"] == 0
        )

    return results


def audit_experiment(
    csv_path: Path,
    exp_num: int,
):

    df = pd.read_csv(
        csv_path
    ).copy()

    required = (
        ["participant_id", "condition"]
        + FUSED_FEATURES
    )

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Experiment {exp_num}: "
            f"missing columns: {missing}"
        )

    df["participant_id"] = (
        df["participant_id"]
        .astype(str)
    )

    participants = sorted(
        df["participant_id"]
        .unique()
    )

    inner_records = []
    scaler_records = []
    outer_summaries = []

    for (
        outer_fold_id,
        outer_test_subject,
    ) in enumerate(
        participants,
        start=1,
    ):

        outer_test_mask = (
            df["participant_id"]
            .eq(
                outer_test_subject
            )
        )

        outer_train = (
            df.loc[
                ~outer_test_mask
            ]
            .copy()
        )

        outer_test = (
            df.loc[
                outer_test_mask
            ]
            .copy()
        )

        outer_train_subjects = sorted(
            outer_train[
                "participant_id"
            ].unique()
        )

        inner_val_sequence = []

        for (
            inner_fold_id,
            inner_val_subject,
        ) in enumerate(
            outer_train_subjects,
            start=1,
        ):

            inner_val_mask = (
                outer_train[
                    "participant_id"
                ].eq(
                    inner_val_subject
                )
            )

            inner_train = (
                outer_train.loc[
                    ~inner_val_mask
                ]
                .copy()
            )

            inner_val = (
                outer_train.loc[
                    inner_val_mask
                ]
                .copy()
            )

            inner_train_subjects = sorted(
                inner_train[
                    "participant_id"
                ].unique()
            )

            inner_val_subjects = sorted(
                inner_val[
                    "participant_id"
                ].unique()
            )

            inner_val_sequence.append(
                inner_val_subject
            )

            structure_pass = (
                outer_test_subject
                not in inner_train_subjects

                and outer_test_subject
                not in inner_val_subjects

                and inner_val_subject
                not in inner_train_subjects

                and inner_val_subjects
                == [inner_val_subject]

                and len(
                    inner_train_subjects
                )
                == (
                    len(
                        outer_train_subjects
                    )
                    - 1
                )

                and (
                    len(inner_train)
                    + len(inner_val)
                    == len(outer_train)
                )
            )

            inner_records.append(
                {
                    "experiment":
                        exp_num,

                    "outer_fold_id":
                        outer_fold_id,

                    "outer_test_participant":
                        outer_test_subject,

                    "inner_fold_id":
                        inner_fold_id,

                    "inner_validation_participant":
                        inner_val_subject,

                    "outer_train_participants":
                        len(
                            outer_train_subjects
                        ),

                    "inner_train_participants":
                        len(
                            inner_train_subjects
                        ),

                    "inner_validation_participants":
                        len(
                            inner_val_subjects
                        ),

                    "inner_train_rows":
                        len(inner_train),

                    "inner_validation_rows":
                        len(inner_val),

                    "outer_test_rows":
                        len(outer_test),

                    "outer_test_absent_inner_train":
                        outer_test_subject
                        not in inner_train_subjects,

                    "outer_test_absent_inner_validation":
                        outer_test_subject
                        not in inner_val_subjects,

                    "inner_validation_absent_inner_train":
                        inner_val_subject
                        not in inner_train_subjects,

                    "structure_pass":
                        structure_pass,
                }
            )

            # Engineering-only scaler audit.
            # NO classifier is trained here.
            for (
                modality,
                features,
            ) in MODALITIES.items():

                X_train = (
                    inner_train[
                        features
                    ]
                    .to_numpy(
                        dtype=float
                    )
                )

                X_val = (
                    inner_val[
                        features
                    ]
                    .to_numpy(
                        dtype=float
                    )
                )

                X_outer_test = (
                    outer_test[
                        features
                    ]
                    .to_numpy(
                        dtype=float
                    )
                )

                scaler = (
                    StandardScaler()
                )

                scaler.fit(
                    X_train
                )

                mean_before = (
                    scaler.mean_
                    .copy()
                )

                var_before = (
                    scaler.var_
                    .copy()
                )

                scale_before = (
                    scaler.scale_
                    .copy()
                )

                manual_mean = (
                    np.mean(
                        X_train,
                        axis=0,
                    )
                )

                manual_var = (
                    np.var(
                        X_train,
                        axis=0,
                        ddof=0,
                    )
                )

                mean_match = (
                    np.allclose(
                        mean_before,
                        manual_mean,
                        rtol=1e-12,
                        atol=1e-12,
                    )
                )

                var_match = (
                    np.allclose(
                        var_before,
                        manual_var,
                        rtol=1e-12,
                        atol=1e-12,
                    )
                )

                # These datasets may only
                # be transformed AFTER fit.
                scaler.transform(
                    X_val
                )

                scaler.transform(
                    X_outer_test
                )

                unchanged = (
                    np.array_equal(
                        mean_before,
                        scaler.mean_,
                    )

                    and np.array_equal(
                        var_before,
                        scaler.var_,
                    )

                    and np.array_equal(
                        scale_before,
                        scaler.scale_,
                    )
                )

                forbidden_absent = (
                    outer_test_subject
                    not in inner_train_subjects

                    and inner_val_subject
                    not in inner_train_subjects
                )

                scaler_pass = bool(
                    forbidden_absent
                    and mean_match
                    and var_match
                    and unchanged
                )

                scaler_records.append(
                    {
                        "experiment":
                            exp_num,

                        "outer_fold_id":
                            outer_fold_id,

                        "outer_test_participant":
                            outer_test_subject,

                        "inner_fold_id":
                            inner_fold_id,

                        "inner_validation_participant":
                            inner_val_subject,

                        "modality":
                            modality,

                        "feature_count":
                            len(features),

                        "scaler_fit_rows":
                            len(
                                inner_train
                            ),

                        "scaler_fit_participants":
                            len(
                                inner_train_subjects
                            ),

                        "outer_test_absent_from_scaler_fit":
                            outer_test_subject
                            not in inner_train_subjects,

                        "inner_validation_absent_from_scaler_fit":
                            inner_val_subject
                            not in inner_train_subjects,

                        "scaler_mean_matches_manual_inner_train":
                            bool(
                                mean_match
                            ),

                        "scaler_var_matches_manual_inner_train":
                            bool(
                                var_match
                            ),

                        "scaler_unchanged_after_validation_and_outer_test_transform":
                            bool(
                                unchanged
                            ),

                        "scaler_pass":
                            scaler_pass,
                    }
                )

        outer_summary_pass = (
            len(
                inner_val_sequence
            )
            == EXPECTED_INNER_FOLDS[
                exp_num
            ]

            and len(
                set(
                    inner_val_sequence
                )
            )
            == len(
                inner_val_sequence
            )

            and set(
                inner_val_sequence
            )
            == set(
                outer_train_subjects
            )
        )

        outer_summaries.append(
            {
                "experiment":
                    exp_num,

                "outer_fold_id":
                    outer_fold_id,

                "outer_test_participant":
                    outer_test_subject,

                "outer_train_participants":
                    len(
                        outer_train_subjects
                    ),

                "inner_fold_count":
                    len(
                        inner_val_sequence
                    ),

                "every_outer_train_subject_validates_once":
                    outer_summary_pass,
            }
        )

    summary = {
        "experiment":
            exp_num,

        "rows":
            len(df),

        "participants":
            len(participants),

        "outer_folds":
            len(participants),

        "expected_outer_folds":
            EXPECTED_OUTER_FOLDS[
                exp_num
            ],

        "expected_inner_folds_per_outer":
            EXPECTED_INNER_FOLDS[
                exp_num
            ],

        "inner_fold_records":
            len(
                inner_records
            ),

        "scaler_audit_records":
            len(
                scaler_records
            ),

        "all_inner_structures_pass":
            all(
                r["structure_pass"]
                for r
                in inner_records
            ),

        "all_outer_train_subjects_validate_once":
            all(
                r[
                    "every_outer_train_subject_validates_once"
                ]
                for r
                in outer_summaries
            ),

        "all_scaler_audits_pass":
            all(
                r["scaler_pass"]
                for r
                in scaler_records
            ),
    }

    return (
        summary,
        outer_summaries,
        inner_records,
        scaler_records,
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Phase 6C nested inner-LOSO "
            "engine validation. "
            "NO CLASSIFIER FITTING / "
            "NO RESEARCH PERFORMANCE."
        )
    )

    parser.add_argument(
        "--exp2",
        required=True,
        help=(
            "Experiment 2 "
            "V2 feature CSV"
        ),
    )

    parser.add_argument(
        "--exp3",
        required=True,
        help=(
            "Experiment 3 "
            "V2 feature CSV"
        ),
    )

    parser.add_argument(
        "--outdir",
        required=True,
        help=(
            "Output directory "
            "for Phase 6C audit"
        ),
    )

    args = parser.parse_args()

    exp2_path = Path(
        args.exp2
    )

    exp3_path = Path(
        args.exp3
    )

    outdir = Path(
        args.outdir
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checks = []
    technical_errors = []

    summaries = {}

    all_outer = []
    all_inner = []
    all_scalers = []

    try:

        for (
            exp_num,
            path,
        ) in [
            (2, exp2_path),
            (3, exp3_path),
        ]:

            (
                summary,
                outer,
                inner,
                scalers,
            ) = audit_experiment(
                path,
                exp_num,
            )

            summaries[
                str(exp_num)
            ] = summary

            all_outer.extend(
                outer
            )

            all_inner.extend(
                inner
            )

            all_scalers.extend(
                scalers
            )

    except Exception as exc:

        technical_errors.append(
            str(exc)
        )

    grid_record = {
        "model_preprocessing":
            MODEL_PREPROCESSING,

        "SVM":
            SVM_GRID,

        "Random Forest":
            RF_GRID,

        "kNN":
            KNN_GRID,
    }

    tie_tests = (
        tie_break_unit_tests()
    )

    if not technical_errors:

        s2 = summaries["2"]
        s3 = summaries["3"]

        add_check(
            checks,
            1,
            (
                "Experiment 2 outer "
                "folds remain 25"
            ),
            s2["outer_folds"]
            == 25,
            f"actual={s2['outer_folds']}",
        )

        add_check(
            checks,
            2,
            (
                "Experiment 3 outer "
                "folds remain 18"
            ),
            s3["outer_folds"]
            == 18,
            f"actual={s3['outer_folds']}",
        )

        add_check(
            checks,
            3,
            (
                "Experiment 2 has "
                "24 inner LOSO folds "
                "inside every outer fold"
            ),
            all(
                r["inner_fold_count"]
                == 24
                for r
                in all_outer
                if r[
                    "experiment"
                ] == 2
            ),
            (
                "25 outer folds checked; "
                "expected 24 inner folds each."
            ),
        )

        add_check(
            checks,
            4,
            (
                "Experiment 3 has "
                "17 inner LOSO folds "
                "inside every outer fold"
            ),
            all(
                r["inner_fold_count"]
                == 17
                for r
                in all_outer
                if r[
                    "experiment"
                ] == 3
            ),
            (
                "18 outer folds checked; "
                "expected 17 inner folds each."
            ),
        )

        add_check(
            checks,
            5,
            (
                "Outer-test participant "
                "never enters inner "
                "training or validation"
            ),
            all(
                r[
                    "outer_test_absent_inner_train"
                ]
                and r[
                    "outer_test_absent_inner_validation"
                ]
                for r
                in all_inner
            ),
            (
                "inner_fold_records_checked="
                f"{len(all_inner)}"
            ),
        )

        add_check(
            checks,
            6,
            (
                "Inner validation participant "
                "is isolated from "
                "inner training"
            ),
            all(
                r[
                    "inner_validation_absent_inner_train"
                ]
                for r
                in all_inner
            ),
            (
                "inner_fold_records_checked="
                f"{len(all_inner)}"
            ),
        )

        add_check(
            checks,
            7,
            (
                "Every outer-training "
                "participant serves exactly "
                "once as inner validation"
            ),
            all(
                r[
                    "every_outer_train_subject_validates_once"
                ]
                for r
                in all_outer
            ),
            (
                "outer_folds_checked="
                f"{len(all_outer)}"
            ),
        )

        add_check(
            checks,
            8,
            (
                "StandardScaler is fit "
                "only on inner-training "
                "participants"
            ),
            all(
                r[
                    "outer_test_absent_from_scaler_fit"
                ]
                and r[
                    "inner_validation_absent_from_scaler_fit"
                ]
                for r
                in all_scalers
            ),
            (
                "scaler_fits_checked="
                f"{len(all_scalers)} "
                "across EEG, ECG, "
                "and EEG+ECG"
            ),
        )

        add_check(
            checks,
            9,
            (
                "Scaler parameters equal "
                "manual inner-training-only "
                "statistics"
            ),
            all(
                r[
                    "scaler_mean_matches_manual_inner_train"
                ]
                and r[
                    "scaler_var_matches_manual_inner_train"
                ]
                for r
                in all_scalers
            ),
            (
                "scaler_fits_checked="
                f"{len(all_scalers)}"
            ),
        )

        add_check(
            checks,
            10,
            (
                "Validation/outer-test "
                "transforms do not alter "
                "fitted scaler parameters"
            ),
            all(
                r[
                    "scaler_unchanged_after_validation_and_outer_test_transform"
                ]
                for r
                in all_scalers
            ),
            (
                "scaler_fits_checked="
                f"{len(all_scalers)}"
            ),
        )

        grids_ok = (
            len(SVM_GRID) == 12
            and len(RF_GRID) == 9
            and len(KNN_GRID) == 10

            and SVM_GRID[0]
            == {
                "C": 0.1,
                "gamma": "scale",
            }

            and SVM_GRID[-1]
            == {
                "C": 100,
                "gamma": 0.1,
            }

            and RF_GRID[0]
            == {
                "max_depth": None,
                "min_samples_leaf": 1,
            }

            and RF_GRID[-1]
            == {
                "max_depth": 10,
                "min_samples_leaf": 4,
            }

            and KNN_GRID[0]
            == {
                "n_neighbors": 3,
                "weights": "uniform",
            }

            and KNN_GRID[-1]
            == {
                "n_neighbors": 11,
                "weights": "distance",
            }
        )

        add_check(
            checks,
            11,
            (
                "Frozen hyperparameter "
                "grids and deterministic "
                "order are exact"
            ),
            grids_ok,
            (
                "SVM=12 configs; "
                "RF=9 configs; "
                "kNN=10 configs; "
                "frozen list order preserved."
            ),
        )

        preprocessing_ok = (
            MODEL_PREPROCESSING[
                "SVM"
            ]["standardize"]
            is True

            and MODEL_PREPROCESSING[
                "Random Forest"
            ]["standardize"]
            is False

            and MODEL_PREPROCESSING[
                "kNN"
            ]["standardize"]
            is True
        )

        add_check(
            checks,
            12,
            (
                "Frozen preprocessing "
                "map is exact"
            ),
            preprocessing_ok,
            (
                "SVM=scaled; "
                "Random Forest=unscaled; "
                "kNN=scaled."
            ),
        )

        add_check(
            checks,
            13,
            (
                "Hyperparameter selection "
                "tie-break logic matches "
                "frozen rule"
            ),
            all(
                tie_tests.values()
            ),
            json.dumps(
                tie_tests,
                sort_keys=True,
            ),
        )

    gate = (
        "PASS"
        if (
            not technical_errors
            and checks
            and all(
                c["status"] == "PASS"
                for c
                in checks
            )
        )
        else "FAIL"
    )

    if all_outer:

        pd.DataFrame(
            all_outer
        ).to_csv(
            outdir
            / "phase6c_outer_inner_summary.csv",
            index=False,
        )

    if all_inner:

        pd.DataFrame(
            all_inner
        ).to_csv(
            outdir
            / "phase6c_inner_fold_audit.csv",
            index=False,
        )

    if all_scalers:

        pd.DataFrame(
            all_scalers
        ).to_csv(
            outdir
            / "phase6c_scaler_audit.csv",
            index=False,
        )

    with open(
        outdir
        / "phase6c_grid_order.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            grid_record,
            f,
            indent=2,
        )

    report = {
        "phase":
            (
                "6C — Nested Inner-LOSO "
                "Engine Validation"
            ),

        "classifier_fitting_performed":
            False,

        "scaler_fitting_performed":
            True,

        "research_performance_computed":
            False,

        "gate":
            gate,

        "inputs": {
            "exp2":
                str(
                    exp2_path.resolve()
                ),

            "exp3":
                str(
                    exp3_path.resolve()
                ),
        },

        "summaries":
            summaries,

        "frozen_grid_sizes": {
            "SVM":
                len(SVM_GRID),

            "Random Forest":
                len(RF_GRID),

            "kNN":
                len(KNN_GRID),
        },

        "model_preprocessing":
            MODEL_PREPROCESSING,

        "tie_break_unit_tests":
            tie_tests,

        "checks":
            checks,

        "technical_errors":
            technical_errors,
    }

    with open(
        outdir
        / "phase6c_validation_report.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    text_lines = [
        (
            "PHASE 6C — NESTED "
            "INNER-LOSO ENGINE VALIDATION"
        ),

        (
            "NO CLASSIFIER FITTING / "
            "NO RESEARCH PERFORMANCE COMPUTED"
        ),

        (
            "StandardScaler engineering "
            "fits only"
        ),

        "=" * 72,
    ]

    for c in checks:

        text_lines.append(
            f"[{c['status']:<10}] "
            f"{c['number']:>2}. "
            f"{c['name']}"
        )

        text_lines.append(
            f"             "
            f"{c['details']}"
        )

    if technical_errors:

        text_lines.append(
            "TECHNICAL ERRORS:"
        )

        text_lines.extend(
            f"  - {e}"
            for e
            in technical_errors
        )

    text_lines.extend(
        [
            "=" * 72,

            (
                "FINAL PHASE 6C GATE: "
                f"{gate}"
            ),

            (
                "Inner-fold audit: "
                f"{outdir / 'phase6c_inner_fold_audit.csv'}"
            ),

            (
                "Scaler audit: "
                f"{outdir / 'phase6c_scaler_audit.csv'}"
            ),

            (
                "Grid order: "
                f"{outdir / 'phase6c_grid_order.json'}"
            ),

            (
                "Report JSON: "
                f"{outdir / 'phase6c_validation_report.json'}"
            ),

            (
                "Do not continue to Phase 6D "
                "unless the final gate is PASS."
            ),
        ]
    )

    report_txt = (
        "\n".join(
            text_lines
        )
        + "\n"
    )

    (
        outdir
        / "phase6c_validation_report.txt"
    ).write_text(
        report_txt,
        encoding="utf-8",
    )

    print(
        report_txt,
        end="",
    )


if __name__ == "__main__":
    main()