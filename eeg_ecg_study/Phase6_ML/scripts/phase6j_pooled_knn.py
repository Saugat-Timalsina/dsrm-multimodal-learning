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

from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
)

from sklearn.neighbors import (
    KNeighborsClassifier,
)

from sklearn.preprocessing import (
    StandardScaler,
)


SEED = 2026

EXPECTED_POOLED_SHA256 = (
    "29064d0c1bfa196c8a1a5d5913b0bf4c7418b408f4a032506b80a040db0f8289"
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
        "n_neighbors": n_neighbors,
        "weights": weights,
    }
    for n_neighbors in [
        3,
        5,
        7,
        9,
        11,
    ]
    for weights in [
        "uniform",
        "distance",
    ]
]

EXPECTED_ROWS = 464
EXPECTED_GROUPS = 43
EXPECTED_ATTEND = 232
EXPECTED_DISTRACT = 232
EXPECTED_INNER_FOLDS = 42

EXPECTED_OUTER_RUNS = (
    EXPECTED_GROUPS
    *
    len(MODALITIES)
)

EXPECTED_TUNING_ROWS = (
    EXPECTED_OUTER_RUNS
    *
    len(KNN_GRID)
)

EXPECTED_PREDICTION_ROWS = (
    EXPECTED_ROWS
    *
    len(MODALITIES)
)


def utc_now_iso():

    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(
    path: Path,
):

    h = hashlib.sha256()

    with path.open(
        "rb"
    ) as f:

        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):

            h.update(
                chunk
            )

    return h.hexdigest()


def metric_pair(
    y_true,
    y_pred,
):

    ba = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=[
            "Attend",
            "Distract",
        ],
        average="macro",
        zero_division=0,
    )

    return (
        float(ba),
        float(macro_f1),
    )


def select_best(
    rows,
):
    """
    Frozen rule:

    1. Highest mean inner balanced accuracy.
    2. Higher mean inner macro-F1.
    3. First configuration in frozen grid order.
    """

    return max(
        rows,
        key=lambda row: (
            float(
                row[
                    "mean_inner_balanced_accuracy"
                ]
            ),
            float(
                row[
                    "mean_inner_macro_f1"
                ]
            ),
            -int(
                row[
                    "grid_index"
                ]
            ),
        ),
    )


def make_knn(
    config,
):

    return KNeighborsClassifier(
        n_neighbors=int(
            config[
                "n_neighbors"
            ]
        ),
        weights=config[
            "weights"
        ],
        metric="minkowski",
        p=2,
        n_jobs=-1,
    )


def prepare_inner_folds(
    outer_train,
    features,
):

    groups = sorted(
        outer_train[
            "pooled_group_id"
        ]
        .astype(str)
        .unique()
    )

    prepared = []

    for inner_val_group in groups:

        val_mask = (
            outer_train[
                "pooled_group_id"
            ]
            .astype(str)
            .eq(
                inner_val_group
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

        inner_train_groups = set(
            inner_train[
                "pooled_group_id"
            ]
            .astype(str)
            .unique()
        )

        inner_val_groups = set(
            inner_val[
                "pooled_group_id"
            ]
            .astype(str)
            .unique()
        )

        if (
            inner_val_group
            in
            inner_train_groups
        ):

            raise RuntimeError(
                "Inner validation group leaked "
                "into inner training."
            )

        if (
            inner_val_groups
            !=
            {
                inner_val_group
            }
        ):

            raise RuntimeError(
                "Inner validation fold contains "
                "an unexpected group."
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
                "inner_val_group":
                    inner_val_group,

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

    for fold in (
        prepared_inner_folds
    ):

        model = make_knn(
            config
        )

        model.fit(
            fold[
                "X_train"
            ],
            fold[
                "y_train"
            ],
        )

        y_pred = model.predict(
            fold[
                "X_val"
            ]
        )

        (
            ba,
            macro_f1,
        ) = metric_pair(
            fold[
                "y_val"
            ],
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


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Phase 6J secondary pooled "
            "kNN nested-LOSO analysis. "
            "Uses experiment-qualified "
            "participant groups. "
            "kNN only; no SVM/RF and "
            "no pooled metric aggregation."
        )
    )

    parser.add_argument(
        "--pooled",
        required=True,
        help=(
            "Phase 6J frozen pooled "
            "feature CSV"
        ),
    )

    parser.add_argument(
        "--identity-audit",
        required=True,
        help=(
            "Phase 6J Step 1 "
            "identity-audit JSON"
        ),
    )

    parser.add_argument(
        "--outdir",
        required=True,
        help=(
            "Pooled kNN output directory"
        ),
    )

    args = parser.parse_args()

    np.random.seed(
        SEED
    )

    started_utc = (
        utc_now_iso()
    )

    start_time = (
        time.perf_counter()
    )

    pooled_path = Path(
        args.pooled
    )

    audit_path = Path(
        args.identity_audit
    )

    outdir = Path(
        args.outdir
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pooled_hash = sha256_file(
        pooled_path
    )

    if (
        pooled_hash
        !=
        EXPECTED_POOLED_SHA256
    ):

        raise RuntimeError(
            "Pooled feature-table hash "
            "does not match the locked "
            "Phase 6J input."
        )

    with audit_path.open(
        "r",
        encoding="utf-8",
    ) as f:

        identity_audit = (
            json.load(
                f
            )
        )

    if (
        identity_audit.get(
            "structural_gate"
        )
        !=
        "PASS"
    ):

        raise RuntimeError(
            "Phase 6J identity audit "
            "is not PASS."
        )

    if (
        identity_audit.get(
            "cross_experiment_identity_audit",
            {},
        )
        .get(
            "identity_equivalence_status"
        )
        !=
        "UNRESOLVED_FROM_AVAILABLE_RECORD"
    ):

        raise RuntimeError(
            "Unexpected cross-experiment "
            "identity status."
        )

    df = pd.read_csv(
        pooled_path
    )

    required_columns = {
        "participant_id",
        "source_experiment",
        "pooled_group_id",
        "session",
        "condition",
        "trial",
        *MODALITIES[
            "EEG+ECG"
        ],
    }

    missing = sorted(
        required_columns.difference(
            df.columns
        )
    )

    if missing:

        raise RuntimeError(
            f"Missing pooled columns: "
            f"{missing}"
        )

    df = df.copy()

    for col in [
        "participant_id",
        "pooled_group_id",
        "session",
        "condition",
        "trial",
    ]:

        df[
            col
        ] = (
            df[
                col
            ]
            .astype(str)
        )

    df[
        "source_experiment"
    ] = (
        df[
            "source_experiment"
        ]
        .astype(int)
    )

    # ---------------------------------------------
    # Frozen pooled-input validation.
    # ---------------------------------------------

    if (
        len(
            df
        )
        !=
        EXPECTED_ROWS
    ):

        raise RuntimeError(
            "Pooled row count changed."
        )

    if (
        df[
            "pooled_group_id"
        ]
        .nunique()
        !=
        EXPECTED_GROUPS
    ):

        raise RuntimeError(
            "Pooled group count changed."
        )

    condition_counts = (
        df[
            "condition"
        ]
        .value_counts()
        .to_dict()
    )

    if not (
        condition_counts.get(
            "Attend",
            0,
        )
        ==
        EXPECTED_ATTEND

        and

        condition_counts.get(
            "Distract",
            0,
        )
        ==
        EXPECTED_DISTRACT
    ):

        raise RuntimeError(
            "Pooled class balance changed."
        )

    if (
        set(
            df[
                "source_experiment"
            ].unique()
        )
        !=
        {
            2,
            3,
        }
    ):

        raise RuntimeError(
            "Unexpected source experiment."
        )

    expected_group_ids = (
        "exp"
        +
        df[
            "source_experiment"
        ]
        .astype(str)
        +
        "::"
        +
        df[
            "participant_id"
        ]
    )

    if not (
        df[
            "pooled_group_id"
        ]
        .eq(
            expected_group_ids
        )
        .all()
    ):

        raise RuntimeError(
            "Qualified group IDs changed."
        )

    predictor_values = (
        df[
            MODALITIES[
                "EEG+ECG"
            ]
        ]
        .to_numpy(
            dtype=float
        )
    )

    if not (
        np.isfinite(
            predictor_values
        )
        .all()
    ):

        raise RuntimeError(
            "Non-finite pooled predictors "
            "detected."
        )

    # ---------------------------------------------
    # Pooled nested LOSO.
    # ---------------------------------------------

    groups = sorted(
        df[
            "pooled_group_id"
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
        outer_test_group,
    ) in enumerate(
        groups,
        start=1,
    ):

        print(
            f"Pooled outer fold "
            f"{outer_fold_id}/"
            f"{len(groups)} | "
            f"test={outer_test_group}",
            flush=True,
        )

        test_mask = (
            df[
                "pooled_group_id"
            ]
            .eq(
                outer_test_group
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

        outer_train_groups = set(
            outer_train[
                "pooled_group_id"
            ]
            .unique()
        )

        outer_test_groups = set(
            outer_test[
                "pooled_group_id"
            ]
            .unique()
        )

        if (
            outer_test_group
            in
            outer_train_groups
        ):

            raise RuntimeError(
                "Outer test group leaked "
                "into outer training."
            )

        if (
            outer_test_groups
            !=
            {
                outer_test_group
            }
        ):

            raise RuntimeError(
                "Outer test contains an "
                "unexpected group."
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
                !=
                EXPECTED_INNER_FOLDS
            ):

                raise RuntimeError(
                    "Unexpected inner-fold count."
                )

            config_results = []

            for (
                grid_index,
                config,
            ) in enumerate(
                KNN_GRID
            ):

                result = (
                    evaluate_config(
                        prepared_inner,
                        config,
                    )
                )

                tuning_row = {
                    "modality":
                        modality,

                    "outer_fold_id":
                        outer_fold_id,

                    "outer_test_group":
                        outer_test_group,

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
                    tuning_row
                )

            best = select_best(
                config_results
            )

            for row in config_results:

                row[
                    "selected"
                ] = (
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

            # -----------------------------------------
            # Fresh scaler for full outer training.
            # -----------------------------------------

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
                len(
                    classes
                )
                !=
                2
            ):

                raise RuntimeError(
                    "Outer kNN did not "
                    "contain two classes."
                )

            positive_class = str(
                model.classes_[
                    1
                ]
            )

            positive_index = 1

            selected_rows.append(
                {
                    "modality":
                        modality,

                    "outer_fold_id":
                        outer_fold_id,

                    "outer_test_group":
                        outer_test_group,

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
                        float(
                            best[
                                "mean_inner_balanced_accuracy"
                            ]
                        ),

                    "mean_inner_macro_f1":
                        float(
                            best[
                                "mean_inner_macro_f1"
                            ]
                        ),

                    "inner_fold_count":
                        int(
                            best[
                                "inner_fold_count"
                            ]
                        ),

                    "outer_train_groups":
                        int(
                            len(
                                outer_train_groups
                            )
                        ),

                    "outer_train_rows":
                        int(
                            len(
                                outer_train
                            )
                        ),

                    "outer_test_rows":
                        int(
                            len(
                                outer_test
                            )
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
                    "modality":
                        modality,

                    "outer_fold_id":
                        outer_fold_id,

                    "outer_test_group":
                        outer_test_group,

                    "feature_count":
                        len(
                            features
                        ),

                    "feature_names_json":
                        json.dumps(
                            features
                        ),

                    "scaler_fit_rows":
                        int(
                            len(
                                outer_train
                            )
                        ),

                    "scaler_fit_groups":
                        int(
                            len(
                                outer_train_groups
                            )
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
                        "modality":
                            modality,

                        "outer_fold_id":
                            outer_fold_id,

                        "outer_test_group":
                            outer_test_group,

                        "pooled_group_id":
                            str(
                                row[
                                    "pooled_group_id"
                                ]
                            ),

                        "participant_id":
                            str(
                                row[
                                    "participant_id"
                                ]
                            ),

                        "source_experiment":
                            int(
                                row[
                                    "source_experiment"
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
                                    positive_index,
                                ]
                            ),

                        "probability_positive_class":
                            positive_class,
                    }
                )

            fold_rows.append(
                {
                    "modality":
                        modality,

                    "outer_fold_id":
                        outer_fold_id,

                    "outer_test_group":
                        outer_test_group,

                    "outer_train_groups":
                        int(
                            len(
                                outer_train_groups
                            )
                        ),

                    "outer_test_groups":
                        int(
                            len(
                                outer_test_groups
                            )
                        ),

                    "outer_train_rows":
                        int(
                            len(
                                outer_train
                            )
                        ),

                    "outer_test_rows":
                        int(
                            len(
                                outer_test
                            )
                        ),

                    "held_out_absent_from_train":
                        (
                            outer_test_group
                            not in
                            outer_train_groups
                        ),

                    "test_contains_only_held_out":
                        (
                            outer_test_groups
                            ==
                            {
                                outer_test_group
                            }
                        ),

                    "prediction_rows":
                        int(
                            len(
                                y_pred
                            )
                        ),

                    "prediction_count_matches_test":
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

    pred_df = pd.DataFrame(
        predictions
    )

    tuning_df = pd.DataFrame(
        tuning_rows
    )

    selected_df = pd.DataFrame(
        selected_rows
    )

    scaler_df = pd.DataFrame(
        scaler_rows
    )

    fold_df = pd.DataFrame(
        fold_rows
    )

    # ---------------------------------------------
    # Validation.
    # ---------------------------------------------

    selected_count_ok = (
        tuning_df
        .groupby(
            [
                "modality",
                "outer_fold_id",
            ]
        )[
            "selected"
        ]
        .sum()
        .eq(
            1
        )
        .all()
    )

    selection_reproduction_ok = True

    for _, selected_row in (
        selected_df.iterrows()
    ):

        subset = (
            tuning_df[
                (
                    tuning_df[
                        "modality"
                    ]
                    ==
                    selected_row[
                        "modality"
                    ]
                )
                &
                (
                    tuning_df[
                        "outer_fold_id"
                    ]
                    ==
                    selected_row[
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
                selected_row[
                    "selected_grid_index"
                ]
            )
        ):

            selection_reproduction_ok = False
            break

    prediction_key = [
        "modality",
        "pooled_group_id",
        "session",
        "condition",
        "trial",
    ]

    duplicate_predictions = int(
        pred_df.duplicated(
            prediction_key
        ).sum()
    )

    per_observation_counts = (
        pred_df
        .groupby(
            [
                "pooled_group_id",
                "session",
                "condition",
                "trial",
            ]
        )
        .size()
    )

    each_observation_three_predictions = bool(
        len(
            per_observation_counts
        )
        ==
        EXPECTED_ROWS

        and

        per_observation_counts
        .eq(
            3
        )
        .all()
    )

    probabilities_valid = bool(
        np.isfinite(
            pred_df[
                "positive_class_probability"
            ]
            .to_numpy(
                dtype=float
            )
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
    )

    checks = [
        (
            "Locked pooled SHA-256 matches",
            pooled_hash
            ==
            EXPECTED_POOLED_SHA256,
        ),

        (
            "Identity-audit structural gate is PASS",
            identity_audit.get(
                "structural_gate"
            )
            ==
            "PASS",
        ),

        (
            "Cross-experiment identity remains "
            "explicitly unresolved",
            identity_audit[
                "cross_experiment_identity_audit"
            ][
                "identity_equivalence_status"
            ]
            ==
            "UNRESOLVED_FROM_AVAILABLE_RECORD",
        ),

        (
            "Pooled input contains 464 rows "
            "and 43 qualified groups",
            (
                len(
                    df
                )
                ==
                EXPECTED_ROWS
                and
                df[
                    "pooled_group_id"
                ]
                .nunique()
                ==
                EXPECTED_GROUPS
            ),
        ),

        (
            "Exactly 129 pooled outer kNN runs",
            len(
                selected_df
            )
            ==
            EXPECTED_OUTER_RUNS,
        ),

        (
            "Exactly 1290 tuning-summary rows",
            len(
                tuning_df
            )
            ==
            EXPECTED_TUNING_ROWS,
        ),

        (
            "Every tuning result uses 42 "
            "inner qualified-group folds",
            tuning_df[
                "inner_fold_count"
            ]
            .eq(
                EXPECTED_INNER_FOLDS
            )
            .all(),
        ),

        (
            "Exactly one selected configuration "
            "per outer fold and modality",
            bool(
                selected_count_ok
            ),
        ),

        (
            "Selected configurations reproduce "
            "the frozen selection rule",
            bool(
                selection_reproduction_ok
            ),
        ),

        (
            "Exactly 1392 pooled outer predictions",
            len(
                pred_df
            )
            ==
            EXPECTED_PREDICTION_ROWS,
        ),

        (
            "No duplicate pooled prediction keys",
            duplicate_predictions
            ==
            0,
        ),

        (
            "Every pooled observation receives "
            "one prediction from each modality",
            each_observation_three_predictions,
        ),

        (
            "All outer folds preserve qualified-group "
            "isolation",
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
            "All outer folds produce one prediction "
            "per held-out test row",
            bool(
                fold_df[
                    "prediction_count_matches_test"
                ]
                .all()
            ),
        ),

        (
            "All predicted labels are Attend/Distract",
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
            "All saved kNN probabilities are finite "
            "and within [0,1]",
            probabilities_valid,
        ),

        (
            "Scaler records exist for all "
            "129 pooled outer kNN runs",
            len(
                scaler_df
            )
            ==
            EXPECTED_OUTER_RUNS,
        ),

        (
            "Experiment ID and group IDs "
            "were not used as predictors",
            all(
                metadata
                not in
                MODALITIES[
                    "EEG+ECG"
                ]
                for metadata
                in [
                    "source_experiment",
                    "participant_id",
                    "pooled_group_id",
                    "session",
                    "trial",
                ]
            ),
        ),
    ]

    gate = (
        "PASS"
        if all(
            ok
            for _, ok
            in checks
        )
        else
        "FAIL"
    )

    # ---------------------------------------------
    # Save outputs.
    # ---------------------------------------------

    pred_path = (
        outdir
        /
        "phase6j_knn_outer_predictions.csv"
    )

    tuning_path = (
        outdir
        /
        "phase6j_knn_inner_tuning_summary.csv"
    )

    selected_path = (
        outdir
        /
        "phase6j_knn_selected_hyperparameters.csv"
    )

    scaler_path = (
        outdir
        /
        "phase6j_knn_outer_scalers.csv"
    )

    fold_path = (
        outdir
        /
        "phase6j_knn_fold_audit.csv"
    )

    pred_df.to_csv(
        pred_path,
        index=False,
    )

    tuning_df.to_csv(
        tuning_path,
        index=False,
    )

    selected_df.to_csv(
        selected_path,
        index=False,
    )

    scaler_df.to_csv(
        scaler_path,
        index=False,
    )

    fold_df.to_csv(
        fold_path,
        index=False,
    )

    finished_utc = utc_now_iso()

    elapsed_seconds = float(
        time.perf_counter()
        -
        start_time
    )

    manifest = {
        "phase":
            (
                "6J — Secondary Pooled "
                "Robustness | kNN"
            ),

        "gate":
            gate,

        "secondary_analysis":
            True,

        "seed_record":
            SEED,

        "pooled_input_sha256":
            pooled_hash,

        "grouping":
            (
                "experiment-qualified "
                "participant IDs"
            ),

        "group_count":
            EXPECTED_GROUPS,

        "cross_experiment_identity_status":
            (
                "UNRESOLVED_FROM_AVAILABLE_RECORD"
            ),

        "cross_experiment_identity_limitation":
            (
                "Matching raw participant IDs "
                "appear in both experiments, "
                "but the record does not establish "
                "whether they denote the same "
                "or different people. Potential "
                "same-person leakage cannot "
                "be ruled out."
            ),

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

            "standardization":
                (
                    "StandardScaler fitted "
                    "inside each inner-training "
                    "fold; fresh scaler fitted "
                    "on full outer-training "
                    "data before outer testing"
                ),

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
        },

        "modalities":
            MODALITIES,

        "experiment_id_used_as_predictor":
            False,

        "model_ranking_performed":
            False,

        "research_performance_aggregation_performed":
            False,

        "started_utc":
            started_utc,

        "finished_utc":
            finished_utc,

        "elapsed_seconds":
            elapsed_seconds,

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

        "checks": [
            {
                "name":
                    name,

                "status":
                    (
                        "PASS"
                        if ok
                        else
                        "FAIL"
                    ),
            }
            for name, ok
            in checks
        ],
    }

    manifest_path = (
        outdir
        /
        "phase6j_knn_run_manifest.json"
    )

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            manifest,
            f,
            indent=2,
        )

    lines = [
        (
            "PHASE 6J — SECONDARY "
            "POOLED ROBUSTNESS | kNN"
        ),

        (
            "43 experiment-qualified "
            "outer LOSO groups | "
            "42 inner groups per outer fold"
        ),

        (
            "SECONDARY ANALYSIS ONLY"
        ),

        (
            "Cross-experiment raw identity "
            "remains unresolved and is "
            "retained as a limitation"
        ),

        "=" * 72,
    ]

    for (
        index,
        (name, ok),
    ) in enumerate(
        checks,
        start=1,
    ):

        status = (
            "PASS"
            if ok
            else
            "FAIL"
        )

        lines.append(
            f"[{status:<10}] "
            f"{index:>2}. "
            f"{name}"
        )

    lines.extend(
        [
            "=" * 72,

            (
                "FINAL POOLED kNN GATE: "
                f"{gate}"
            ),

            (
                "Outer predictions: "
                f"{pred_path}"
            ),

            (
                "Inner tuning: "
                f"{tuning_path}"
            ),

            (
                "Selected hyperparameters: "
                f"{selected_path}"
            ),

            (
                "Outer scalers: "
                f"{scaler_path}"
            ),

            (
                "Fold audit: "
                f"{fold_path}"
            ),

            (
                "Run manifest: "
                f"{manifest_path}"
            ),

            (
                "Do not continue to pooled "
                "metric aggregation until "
                "this kNN gate is PASS and "
                "outputs are reviewed."
            ),
        ]
    )

    report_text = (
        "\n".join(
            lines
        )
        +
        "\n"
    )

    (
        outdir
        /
        "phase6j_knn_validation_report.txt"
    ).write_text(
        report_text,
        encoding="utf-8",
    )

    print(
        report_text
    )


if __name__ == "__main__":
    main()