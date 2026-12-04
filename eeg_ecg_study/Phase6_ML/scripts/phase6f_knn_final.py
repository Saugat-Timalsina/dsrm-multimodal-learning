from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


SEED = 2026

EXPECTED_MANIFEST_SHA256 = (
    "94d21acc379ea5f70e87ac70878768857a882aa2862874d4069074f142f642e3"
)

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

MODALITIES = {
    "EEG": EEG_FEATURES,
    "ECG": ECG_FEATURES,
    "EEG+ECG": EEG_FEATURES + ECG_FEATURES,
}

KNN_GRID = [
    {
        "n_neighbors": k,
        "weights": weights,
    }
    for k in [3, 5, 7, 9, 11]
    for weights in ["uniform", "distance"]
]

EXPECTED = {
    2: {
        "participants": 25,
        "rows": 250,
        "inner_folds": 24,
    },
    3: {
        "participants": 18,
        "rows": 214,
        "inner_folds": 17,
    },
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def metric_pair(y_true, y_pred):
    ba = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=["Attend", "Distract"],
        average="macro",
        zero_division=0,
    )

    return float(ba), float(macro_f1)


def select_best(rows):
    """
    Frozen selection rule:

    1. Highest mean inner-fold balanced accuracy.
    2. If tied, highest mean inner-fold macro-F1.
    3. If still tied, first configuration
       in frozen grid order.
    """

    return max(
        rows,
        key=lambda r: (
            float(
                r["mean_inner_balanced_accuracy"]
            ),
            float(
                r["mean_inner_macro_f1"]
            ),
            -int(
                r["grid_index"]
            ),
        ),
    )


def make_knn(config):
    return KNeighborsClassifier(
        n_neighbors=int(
            config["n_neighbors"]
        ),
        weights=config["weights"],
        metric="minkowski",
        p=2,
        n_jobs=-1,
    )


def prepare_inner_folds(
    outer_train,
    features,
):
    subjects = sorted(
        outer_train[
            "participant_id"
        ]
        .astype(str)
        .unique()
    )

    prepared = []

    for inner_val_subject in subjects:
        val_mask = (
            outer_train[
                "participant_id"
            ]
            .astype(str)
            .eq(
                inner_val_subject
            )
        )

        inner_train = (
            outer_train.loc[
                ~val_mask
            ]
            .copy()
        )

        inner_val = (
            outer_train.loc[
                val_mask
            ]
            .copy()
        )

        inner_train_subjects = set(
            inner_train[
                "participant_id"
            ]
            .astype(str)
            .unique()
        )

        inner_val_subjects = set(
            inner_val[
                "participant_id"
            ]
            .astype(str)
            .unique()
        )

        if (
            inner_val_subject
            in inner_train_subjects
        ):
            raise RuntimeError(
                "Inner validation participant leaked "
                "into inner training."
            )

        if (
            inner_val_subjects
            != {inner_val_subject}
        ):
            raise RuntimeError(
                "Inner validation fold contains "
                "an unexpected participant."
            )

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

        y_train = (
            inner_train[
                "condition"
            ]
            .astype(str)
            .to_numpy()
        )

        y_val = (
            inner_val[
                "condition"
            ]
            .astype(str)
            .to_numpy()
        )

        scaler = StandardScaler()

        X_train_scaled = (
            scaler.fit_transform(
                X_train
            )
        )

        X_val_scaled = (
            scaler.transform(
                X_val
            )
        )

        prepared.append(
            {
                "inner_val_subject":
                    inner_val_subject,

                "X_train":
                    X_train_scaled,

                "y_train":
                    y_train,

                "X_val":
                    X_val_scaled,

                "y_val":
                    y_val,
            }
        )

    return prepared


def evaluate_config(
    prepared_inner_folds,
    config,
):
    ba_scores = []
    f1_scores = []

    for fold in prepared_inner_folds:
        model = make_knn(
            config
        )

        model.fit(
            fold["X_train"],
            fold["y_train"],
        )

        y_pred = model.predict(
            fold["X_val"]
        )

        ba, macro_f1 = metric_pair(
            fold["y_val"],
            y_pred,
        )

        ba_scores.append(
            ba
        )

        f1_scores.append(
            macro_f1
        )

    return {
        "mean_inner_balanced_accuracy":
            float(
                np.mean(
                    ba_scores
                )
            ),

        "mean_inner_macro_f1":
            float(
                np.mean(
                    f1_scores
                )
            ),

        "inner_fold_count":
            len(
                prepared_inner_folds
            ),
    }


def run_experiment(
    df,
    exp_num,
):
    df = df.copy()

    df["participant_id"] = (
        df[
            "participant_id"
        ]
        .astype(str)
    )

    participants = sorted(
        df[
            "participant_id"
        ]
        .unique()
    )

    predictions = []
    tuning_rows = []
    selected_rows = []
    scaler_rows = []
    fold_rows = []

    for (
        outer_fold_id,
        outer_test_subject,
    ) in enumerate(
        participants,
        start=1,
    ):
        print(
            f"Experiment {exp_num} | "
            f"outer fold "
            f"{outer_fold_id}/"
            f"{len(participants)} | "
            f"test={outer_test_subject}",
            flush=True,
        )

        test_mask = (
            df[
                "participant_id"
            ]
            .eq(
                outer_test_subject
            )
        )

        outer_train = (
            df.loc[
                ~test_mask
            ]
            .copy()
        )

        outer_test = (
            df.loc[
                test_mask
            ]
            .copy()
        )

        outer_train_subjects = sorted(
            outer_train[
                "participant_id"
            ]
            .unique()
        )

        outer_test_subjects = sorted(
            outer_test[
                "participant_id"
            ]
            .unique()
        )

        if (
            outer_test_subject
            in outer_train_subjects
        ):
            raise RuntimeError(
                "Outer-test participant leaked "
                "into outer training."
            )

        if (
            outer_test_subjects
            != [outer_test_subject]
        ):
            raise RuntimeError(
                "Outer test set contains "
                "an unexpected participant."
            )

        for (
            modality,
            features,
        ) in MODALITIES.items():

            print(
                f"  modality={modality} | "
                "tuning 10 configs",
                flush=True,
            )

            prepared_inner = (
                prepare_inner_folds(
                    outer_train,
                    features,
                )
            )

            if (
                len(
                    prepared_inner
                )
                != EXPECTED[
                    exp_num
                ]["inner_folds"]
            ):
                raise RuntimeError(
                    f"Experiment {exp_num} "
                    f"outer fold "
                    f"{outer_fold_id}: "
                    "unexpected inner-fold count."
                )

            config_results = []

            for (
                grid_index,
                config,
            ) in enumerate(
                KNN_GRID
            ):
                print(
                    f"    config "
                    f"{grid_index + 1}/10 | "
                    f"k="
                    f"{config['n_neighbors']} | "
                    f"weights="
                    f"{config['weights']}",
                    flush=True,
                )

                result = (
                    evaluate_config(
                        prepared_inner,
                        config,
                    )
                )

                row = {
                    "experiment":
                        exp_num,

                    "modality":
                        modality,

                    "outer_fold_id":
                        outer_fold_id,

                    "outer_test_participant":
                        outer_test_subject,

                    "grid_index":
                        grid_index,

                    "n_neighbors":
                        config[
                            "n_neighbors"
                        ],

                    "weights":
                        config[
                            "weights"
                        ],

                    **result,
                }

                config_results.append(
                    row
                )

            best = select_best(
                config_results
            )

            for row in config_results:
                row["selected"] = (
                    int(
                        row[
                            "grid_index"
                        ]
                    )
                    ==
                    int(
                        best[
                            "grid_index"
                        ]
                    )
                )

                tuning_rows.append(
                    row
                )

            X_train = (
                outer_train[
                    features
                ]
                .to_numpy(
                    dtype=float
                )
            )

            X_test = (
                outer_test[
                    features
                ]
                .to_numpy(
                    dtype=float
                )
            )

            y_train = (
                outer_train[
                    "condition"
                ]
                .astype(str)
                .to_numpy()
            )

            scaler = StandardScaler()

            X_train_scaled = (
                scaler.fit_transform(
                    X_train
                )
            )

            X_test_scaled = (
                scaler.transform(
                    X_test
                )
            )

            chosen_config = {
                "n_neighbors":
                    int(
                        best[
                            "n_neighbors"
                        ]
                    ),

                "weights":
                    best[
                        "weights"
                    ],
            }

            model = make_knn(
                chosen_config
            )

            model.fit(
                X_train_scaled,
                y_train,
            )

            y_pred = model.predict(
                X_test_scaled
            )

            probabilities = (
                model.predict_proba(
                    X_test_scaled
                )
            )

            classes = (
                model.classes_
                .tolist()
            )

            if (
                len(classes)
                != 2
            ):
                raise RuntimeError(
                    "kNN outer model did not "
                    "contain exactly two classes."
                )

            positive_class = str(
                model.classes_[1]
            )

            selected_rows.append(
                {
                    "experiment":
                        exp_num,

                    "modality":
                        modality,

                    "outer_fold_id":
                        outer_fold_id,

                    "outer_test_participant":
                        outer_test_subject,

                    "selected_grid_index":
                        int(
                            best[
                                "grid_index"
                            ]
                        ),

                    "selected_n_neighbors":
                        chosen_config[
                            "n_neighbors"
                        ],

                    "selected_weights":
                        chosen_config[
                            "weights"
                        ],

                    "mean_inner_balanced_accuracy":
                        best[
                            "mean_inner_balanced_accuracy"
                        ],

                    "mean_inner_macro_f1":
                        best[
                            "mean_inner_macro_f1"
                        ],

                    "inner_fold_count":
                        int(
                            best[
                                "inner_fold_count"
                            ]
                        ),

                    "outer_train_participants":
                        len(
                            outer_train_subjects
                        ),

                    "outer_train_rows":
                        len(
                            outer_train
                        ),

                    "outer_test_rows":
                        len(
                            outer_test
                        ),

                    "classes_json":
                        json.dumps(
                            classes
                        ),

                    "probability_positive_class":
                        positive_class,
                }
            )

            scaler_rows.append(
                {
                    "experiment":
                        exp_num,

                    "modality":
                        modality,

                    "outer_fold_id":
                        outer_fold_id,

                    "outer_test_participant":
                        outer_test_subject,

                    "feature_count":
                        len(
                            features
                        ),

                    "feature_names_json":
                        json.dumps(
                            features
                        ),

                    "scaler_fit_rows":
                        len(
                            outer_train
                        ),

                    "scaler_fit_participants":
                        len(
                            outer_train_subjects
                        ),

                    "scaler_n_samples_seen":
                        int(
                            scaler.n_samples_seen_
                        ),

                    "scaler_mean_json":
                        json.dumps(
                            scaler.mean_
                            .tolist()
                        ),

                    "scaler_var_json":
                        json.dumps(
                            scaler.var_
                            .tolist()
                        ),

                    "scaler_scale_json":
                        json.dumps(
                            scaler.scale_
                            .tolist()
                        ),
                }
            )

            for (
                local_i,
                (_, row),
            ) in enumerate(
                outer_test.iterrows()
            ):
                predictions.append(
                    {
                        "experiment":
                            exp_num,

                        "modality":
                            modality,

                        "outer_fold_id":
                            outer_fold_id,

                        "outer_test_participant":
                            outer_test_subject,

                        "participant_id":
                            str(
                                row[
                                    "participant_id"
                                ]
                            ),

                        "session":
                            str(
                                row[
                                    "session"
                                ]
                            ),

                        "condition":
                            str(
                                row[
                                    "condition"
                                ]
                            ),

                        "trial":
                            str(
                                row[
                                    "trial"
                                ]
                            ),

                        "predicted_label":
                            str(
                                y_pred[
                                    local_i
                                ]
                            ),

                        "positive_class_probability":
                            float(
                                probabilities[
                                    local_i,
                                    1,
                                ]
                            ),

                        "probability_positive_class":
                            positive_class,
                    }
                )

            fold_rows.append(
                {
                    "experiment":
                        exp_num,

                    "modality":
                        modality,

                    "outer_fold_id":
                        outer_fold_id,

                    "outer_test_participant":
                        outer_test_subject,

                    "outer_train_participants":
                        len(
                            outer_train_subjects
                        ),

                    "outer_test_participants":
                        len(
                            outer_test_subjects
                        ),

                    "outer_train_rows":
                        len(
                            outer_train
                        ),

                    "outer_test_rows":
                        len(
                            outer_test
                        ),

                    "held_out_absent_from_train":
                        (
                            outer_test_subject
                            not in
                            outer_train_subjects
                        ),

                    "test_contains_only_held_out":
                        (
                            outer_test_subjects
                            ==
                            [
                                outer_test_subject
                            ]
                        ),

                    "prediction_rows":
                        len(
                            y_pred
                        ),

                    "prediction_count_matches_test_rows":
                        (
                            len(
                                y_pred
                            )
                            ==
                            len(
                                outer_test
                            )
                        ),
                }
            )

    return (
        predictions,
        tuning_rows,
        selected_rows,
        scaler_rows,
        fold_rows,
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Phase 6F final kNN "
            "nested-LOSO analysis using "
            "frozen V2 inputs. "
            "kNN only; no SVM/Random Forest "
            "and no final metric aggregation."
        )
    )

    parser.add_argument(
        "--exp2",
        required=True,
        help="Experiment 2 V2 CSV",
    )

    parser.add_argument(
        "--exp3",
        required=True,
        help="Experiment 3 V2 CSV",
    )

    parser.add_argument(
        "--manifest",
        required=True,
        help="Phase 5 V2 freeze manifest",
    )

    parser.add_argument(
        "--outdir",
        required=True,
        help="Phase 6F output directory",
    )

    args = parser.parse_args()

    np.random.seed(
        SEED
    )

    started_utc = (
        utc_now_iso()
    )

    start_perf = (
        time.perf_counter()
    )

    exp2_path = Path(
        args.exp2
    )

    exp3_path = Path(
        args.exp3
    )

    manifest_path = Path(
        args.manifest
    )

    outdir = Path(
        args.outdir
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        manifest = json.load(
            f
        )

    actual_hashes = {
        "exp2":
            sha256_file(
                exp2_path
            ),

        "exp3":
            sha256_file(
                exp3_path
            ),

        "manifest":
            sha256_file(
                manifest_path
            ),
    }

    expected_hashes = {
        "exp2":
            manifest[
                "experiment_2"
            ][
                "feature_table_sha256"
            ],

        "exp3":
            manifest[
                "experiment_3"
            ][
                "feature_table_sha256"
            ],

        "manifest":
            EXPECTED_MANIFEST_SHA256,
    }

    for key in [
        "exp2",
        "exp3",
        "manifest",
    ]:
        if (
            actual_hashes[
                key
            ]
            !=
            expected_hashes[
                key
            ]
        ):
            raise RuntimeError(
                f"{key} hash does not "
                "match the frozen record."
            )

    exp2 = pd.read_csv(
        exp2_path
    )

    exp3 = pd.read_csv(
        exp3_path
    )

    required_cols = {
        "participant_id",
        "session",
        "condition",
        "trial",
        *MODALITIES[
            "EEG+ECG"
        ],
    }

    for (
        exp_num,
        df,
    ) in [
        (2, exp2),
        (3, exp3),
    ]:
        missing = sorted(
            required_cols
            .difference(
                df.columns
            )
        )

        if missing:
            raise RuntimeError(
                f"Experiment "
                f"{exp_num} "
                f"missing columns: "
                f"{missing}"
            )

        if (
            len(df)
            !=
            EXPECTED[
                exp_num
            ]["rows"]
        ):
            raise RuntimeError(
                f"Experiment "
                f"{exp_num} "
                "row count changed."
            )

        if (
            df[
                "participant_id"
            ]
            .nunique()
            !=
            EXPECTED[
                exp_num
            ]["participants"]
        ):
            raise RuntimeError(
                f"Experiment "
                f"{exp_num} "
                "participant count changed."
            )

    all_predictions = []
    all_tuning = []
    all_selected = []
    all_scalers = []
    all_folds = []

    for (
        exp_num,
        df,
    ) in [
        (2, exp2),
        (3, exp3),
    ]:
        (
            predictions,
            tuning,
            selected,
            scalers,
            folds,
        ) = run_experiment(
            df,
            exp_num,
        )

        all_predictions.extend(
            predictions
        )

        all_tuning.extend(
            tuning
        )

        all_selected.extend(
            selected
        )

        all_scalers.extend(
            scalers
        )

        all_folds.extend(
            folds
        )

    pred_df = pd.DataFrame(
        all_predictions
    )

    tuning_df = pd.DataFrame(
        all_tuning
    )

    selected_df = pd.DataFrame(
        all_selected
    )

    scaler_df = pd.DataFrame(
        all_scalers
    )

    fold_df = pd.DataFrame(
        all_folds
    )

    expected_outer_model_runs = (
        (25 + 18) * 3
    )

    expected_tuning_rows = (
        expected_outer_model_runs
        * len(
            KNN_GRID
        )
    )

    expected_prediction_rows = (
        (250 + 214) * 3
    )

    selected_count_ok = (
        tuning_df
        .groupby(
            [
                "experiment",
                "modality",
                "outer_fold_id",
            ],
            dropna=False,
        )["selected"]
        .sum()
        .eq(1)
        .all()
    )

    selected_matches_summary = (
        True
    )

    for _, srow in (
        selected_df.iterrows()
    ):
        subset = (
            tuning_df[
                (
                    tuning_df[
                        "experiment"
                    ]
                    ==
                    srow[
                        "experiment"
                    ]
                )
                &
                (
                    tuning_df[
                        "modality"
                    ]
                    ==
                    srow[
                        "modality"
                    ]
                )
                &
                (
                    tuning_df[
                        "outer_fold_id"
                    ]
                    ==
                    srow[
                        "outer_fold_id"
                    ]
                )
            ]
            .to_dict(
                "records"
            )
        )

        best = select_best(
            subset
        )

        if (
            int(
                best[
                    "grid_index"
                ]
            )
            !=
            int(
                srow[
                    "selected_grid_index"
                ]
            )
        ):
            selected_matches_summary = (
                False
            )

            break

    checks = [
        (
            "Frozen Exp2, Exp3, "
            "and manifest hashes match",

            all(
                actual_hashes[k]
                ==
                expected_hashes[k]
                for k
                in expected_hashes
            ),
        ),

        (
            "Exactly 129 outer "
            "kNN model runs",

            len(
                selected_df
            )
            ==
            expected_outer_model_runs,
        ),

        (
            "Exactly 1290 inner "
            "tuning-summary rows",

            len(
                tuning_df
            )
            ==
            expected_tuning_rows,
        ),

        (
            "Exactly 1392 outer "
            "prediction rows",

            len(
                pred_df
            )
            ==
            expected_prediction_rows,
        ),

        (
            "Exactly one selected "
            "configuration per "
            "outer fold/modality",

            bool(
                selected_count_ok
            ),
        ),

        (
            "Selected configurations "
            "reproduce frozen "
            "selection rule",

            bool(
                selected_matches_summary
            ),
        ),

        (
            "All outer folds preserve "
            "subject isolation",

            bool(
                fold_df[
                    "held_out_absent_from_train"
                ]
                .all()

                and

                fold_df[
                    "test_contains_only_held_out"
                ]
                .all()
            ),
        ),

        (
            "Every outer test row receives "
            "one prediction per modality",

            bool(
                fold_df[
                    "prediction_count_matches_test_rows"
                ]
                .all()
            ),
        ),

        (
            "All predicted labels are "
            "Attend/Distract",

            set(
                pred_df[
                    "predicted_label"
                ]
                .unique()
            )
            .issubset(
                {
                    "Attend",
                    "Distract",
                }
            ),
        ),

        (
            "All positive-class probabilities "
            "are finite and within [0,1]",

            bool(
                np.isfinite(
                    pred_df[
                        "positive_class_probability"
                    ]
                )
                .all()

                and

                pred_df[
                    "positive_class_probability"
                ]
                .between(
                    0.0,
                    1.0,
                )
                .all()
            ),
        ),

        (
            "Scaler records exist for "
            "all 129 outer kNN runs",

            len(
                scaler_df
            )
            ==
            expected_outer_model_runs,
        ),
    ]

    gate = (
        "PASS"
        if all(
            ok
            for _, ok
            in checks
        )
        else "FAIL"
    )

    pred_df.to_csv(
        outdir
        / "phase6f_knn_outer_predictions.csv",
        index=False,
    )

    tuning_df.to_csv(
        outdir
        / "phase6f_knn_inner_tuning_summary.csv",
        index=False,
    )

    selected_df.to_csv(
        outdir
        / "phase6f_knn_selected_hyperparameters.csv",
        index=False,
    )

    scaler_df.to_csv(
        outdir
        / "phase6f_knn_outer_scalers.csv",
        index=False,
    )

    fold_df.to_csv(
        outdir
        / "phase6f_knn_fold_audit.csv",
        index=False,
    )

    finished_utc = (
        utc_now_iso()
    )

    elapsed_seconds = (
        time.perf_counter()
        -
        start_perf
    )

    run_manifest = {
        "phase":
            "6F — Final kNN Analysis",

        "gate":
            gate,

        "seed_record":
            SEED,

        "started_utc":
            started_utc,

        "finished_utc":
            finished_utc,

        "elapsed_seconds":
            float(
                elapsed_seconds
            ),

        "input_hashes":
            actual_hashes,

        "expected_hashes":
            expected_hashes,

        "model": {
            "class":
                (
                    "sklearn.neighbors."
                    "KNeighborsClassifier"
                ),

            "fixed_parameters": {
                "metric":
                    "minkowski",

                "p":
                    2,
            },

            "computational_parameter": {
                "n_jobs":
                    -1,
            },

            "grid":
                KNN_GRID,

            "selection_rule": [
                (
                    "highest mean inner-fold "
                    "balanced accuracy"
                ),
                (
                    "then highest mean "
                    "inner-fold macro-F1"
                ),
                (
                    "then first configuration "
                    "in frozen grid order"
                ),
            ],

            "standardization": (
                "StandardScaler fit on each "
                "inner-training fold for tuning; "
                "fresh StandardScaler fit on full "
                "outer-training data before "
                "outer testing"
            ),
        },

        "modalities":
            MODALITIES,

        "software": {
            "python":
                platform.python_version(),

            "numpy":
                np.__version__,

            "pandas":
                pd.__version__,

            "scikit_learn":
                sklearn.__version__,
        },

        "research_performance_aggregation_performed":
            False,

        "checks": [
            {
                "name":
                    name,

                "status":
                    (
                        "PASS"
                        if ok
                        else "FAIL"
                    ),
            }
            for name, ok
            in checks
        ],
    }

    with (
        outdir
        / "phase6f_knn_run_manifest.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            run_manifest,
            f,
            indent=2,
        )

    lines = [
        "PHASE 6F — FINAL kNN ANALYSIS",

        (
            "Nested subject-independent "
            "LOSO | kNN only"
        ),

        (
            "No final participant-level "
            "performance aggregation "
            "in this phase"
        ),

        "=" * 72,
    ]

    for (
        i,
        (name, ok),
    ) in enumerate(
        checks,
        start=1,
    ):
        status = (
            "PASS"
            if ok
            else "FAIL"
        )

        lines.append(
            f"[{status:<10}] "
            f"{i:>2}. "
            f"{name}"
        )

    lines.extend(
        [
            "=" * 72,

            (
                "FINAL PHASE 6F GATE: "
                f"{gate}"
            ),

            (
                "Outer predictions: "
                f"{outdir / 'phase6f_knn_outer_predictions.csv'}"
            ),

            (
                "Inner tuning: "
                f"{outdir / 'phase6f_knn_inner_tuning_summary.csv'}"
            ),

            (
                "Selected hyperparameters: "
                f"{outdir / 'phase6f_knn_selected_hyperparameters.csv'}"
            ),

            (
                "Outer scalers: "
                f"{outdir / 'phase6f_knn_outer_scalers.csv'}"
            ),

            (
                "Fold audit: "
                f"{outdir / 'phase6f_knn_fold_audit.csv'}"
            ),

            (
                "Run manifest: "
                f"{outdir / 'phase6f_knn_run_manifest.json'}"
            ),

            (
                "Do not continue to Phase 6G "
                "unless the final gate is PASS "
                "and outputs are reviewed."
            ),
        ]
    )

    report_txt = (
        "\n".join(
            lines
        )
        + "\n"
    )

    (
        outdir
        / "phase6f_knn_validation_report.txt"
    ).write_text(
        report_txt,
        encoding="utf-8",
    )

    print(
        report_txt
    )


if __name__ == "__main__":
    main()