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
    confusion_matrix,
    f1_score,
)


BOOTSTRAP_SEED = 2026
BOOTSTRAP_RESAMPLES = 10_000

LABELS = [
    "Attend",
    "Distract",
]

MODEL_ORDER = [
    "SVM",
    "Random Forest",
    "kNN",
]

MODALITY_ORDER = [
    "EEG",
    "ECG",
    "EEG+ECG",
]

EXPECTED = {
    2: {
        "participants": 25,
        "rows_per_modality": 250,
    },
    3: {
        "participants": 18,
        "rows_per_modality": 214,
    },
}

COMMON_REQUIRED_COLUMNS = [
    "experiment",
    "modality",
    "outer_fold_id",
    "outer_test_participant",
    "participant_id",
    "session",
    "condition",
    "trial",
    "predicted_label",
]

OBSERVATION_KEY = [
    "experiment",
    "modality",
    "participant_id",
    "session",
    "condition",
    "trial",
]


def utc_now_iso():
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_prediction_file(
    path,
    model_name,
):
    df = pd.read_csv(path)

    missing = [
        col
        for col
        in COMMON_REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"{model_name}: "
            f"missing required columns: "
            f"{missing}"
        )

    df = df.copy()

    df["experiment"] = (
        df["experiment"]
        .astype(int)
    )

    for col in [
        "modality",
        "outer_test_participant",
        "participant_id",
        "session",
        "condition",
        "trial",
        "predicted_label",
    ]:
        df[col] = (
            df[col]
            .astype(str)
        )

    df["model"] = model_name

    return df


def calculate_participant_metrics(
    predictions,
):
    rows = []

    for exp_num in [2, 3]:

        for model in MODEL_ORDER:

            for modality in MODALITY_ORDER:

                group = predictions[
                    (
                        predictions[
                            "experiment"
                        ]
                        ==
                        exp_num
                    )
                    &
                    (
                        predictions[
                            "model"
                        ]
                        ==
                        model
                    )
                    &
                    (
                        predictions[
                            "modality"
                        ]
                        ==
                        modality
                    )
                ].copy()

                for (
                    participant_id,
                    pg,
                ) in group.groupby(
                    "participant_id",
                    sort=True,
                ):

                    true_labels = set(
                        pg[
                            "condition"
                        ]
                        .unique()
                    )

                    if (
                        true_labels
                        !=
                        set(LABELS)
                    ):
                        raise RuntimeError(
                            f"Experiment "
                            f"{exp_num}, "
                            f"{model}, "
                            f"{modality}, "
                            f"{participant_id}: "
                            "held-out participant "
                            "does not contain both "
                            "Attend and Distract."
                        )

                    y_true = (
                        pg[
                            "condition"
                        ]
                        .to_numpy()
                    )

                    y_pred = (
                        pg[
                            "predicted_label"
                        ]
                        .to_numpy()
                    )

                    cm = confusion_matrix(
                        y_true,
                        y_pred,
                        labels=LABELS,
                    )

                    attend_total = int(
                        cm[
                            0,
                            :
                        ].sum()
                    )

                    distract_total = int(
                        cm[
                            1,
                            :
                        ].sum()
                    )

                    if (
                        attend_total == 0
                        or
                        distract_total == 0
                    ):
                        raise RuntimeError(
                            "A true class is absent "
                            "from a participant fold."
                        )

                    attend_recall = float(
                        cm[
                            0,
                            0
                        ]
                        /
                        attend_total
                    )

                    distract_recall = float(
                        cm[
                            1,
                            1
                        ]
                        /
                        distract_total
                    )

                    balanced_accuracy = float(
                        balanced_accuracy_score(
                            y_true,
                            y_pred,
                        )
                    )

                    macro_f1 = float(
                        f1_score(
                            y_true,
                            y_pred,
                            labels=LABELS,
                            average="macro",
                            zero_division=0,
                        )
                    )

                    manual_ba = (
                        attend_recall
                        +
                        distract_recall
                    ) / 2.0

                    if not np.isclose(
                        balanced_accuracy,
                        manual_ba,
                        rtol=0.0,
                        atol=1e-12,
                    ):
                        raise RuntimeError(
                            "Balanced accuracy "
                            "does not equal "
                            "mean class recall."
                        )

                    rows.append(
                        {
                            "experiment":
                                exp_num,

                            "model":
                                model,

                            "modality":
                                modality,

                            "participant_id":
                                participant_id,

                            "n_trials":
                                int(
                                    len(pg)
                                ),

                            "n_true_attend":
                                attend_total,

                            "n_true_distract":
                                distract_total,

                            "attend_pred_attend":
                                int(
                                    cm[
                                        0,
                                        0
                                    ]
                                ),

                            "attend_pred_distract":
                                int(
                                    cm[
                                        0,
                                        1
                                    ]
                                ),

                            "distract_pred_attend":
                                int(
                                    cm[
                                        1,
                                        0
                                    ]
                                ),

                            "distract_pred_distract":
                                int(
                                    cm[
                                        1,
                                        1
                                    ]
                                ),

                            "attend_recall":
                                attend_recall,

                            "distract_recall":
                                distract_recall,

                            "balanced_accuracy":
                                balanced_accuracy,

                            "macro_f1":
                                macro_f1,
                        }
                    )

    return pd.DataFrame(
        rows
    )


def calculate_performance_summary(
    participant_metrics,
):

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    rows = []

    for exp_num in [2, 3]:

        for model in MODEL_ORDER:

            for modality in MODALITY_ORDER:

                group = (
                    participant_metrics[
                        (
                            participant_metrics[
                                "experiment"
                            ]
                            ==
                            exp_num
                        )
                        &
                        (
                            participant_metrics[
                                "model"
                            ]
                            ==
                            model
                        )
                        &
                        (
                            participant_metrics[
                                "modality"
                            ]
                            ==
                            modality
                        )
                    ]
                    .sort_values(
                        "participant_id"
                    )
                )

                n = len(group)

                ba = (
                    group[
                        "balanced_accuracy"
                    ]
                    .to_numpy(
                        dtype=float
                    )
                )

                macro_f1 = (
                    group[
                        "macro_f1"
                    ]
                    .to_numpy(
                        dtype=float
                    )
                )

                bootstrap_indices = (
                    rng.integers(
                        low=0,
                        high=n,
                        size=(
                            BOOTSTRAP_RESAMPLES,
                            n,
                        ),
                    )
                )

                bootstrap_ba = (
                    ba[
                        bootstrap_indices
                    ]
                    .mean(
                        axis=1
                    )
                )

                bootstrap_f1 = (
                    macro_f1[
                        bootstrap_indices
                    ]
                    .mean(
                        axis=1
                    )
                )

                (
                    ba_low,
                    ba_high,
                ) = np.percentile(
                    bootstrap_ba,
                    [
                        2.5,
                        97.5,
                    ],
                    method="linear",
                )

                (
                    f1_low,
                    f1_high,
                ) = np.percentile(
                    bootstrap_f1,
                    [
                        2.5,
                        97.5,
                    ],
                    method="linear",
                )

                rows.append(
                    {
                        "experiment":
                            exp_num,

                        "model":
                            model,

                        "modality":
                            modality,

                        "n_participants":
                            int(n),

                        "mean_balanced_accuracy":
                            float(
                                ba.mean()
                            ),

                        "balanced_accuracy_ci95_low":
                            float(
                                ba_low
                            ),

                        "balanced_accuracy_ci95_high":
                            float(
                                ba_high
                            ),

                        "mean_macro_f1":
                            float(
                                macro_f1.mean()
                            ),

                        "macro_f1_ci95_low":
                            float(
                                f1_low
                            ),

                        "macro_f1_ci95_high":
                            float(
                                f1_high
                            ),

                        "bootstrap_resamples":
                            BOOTSTRAP_RESAMPLES,

                        "bootstrap_seed":
                            BOOTSTRAP_SEED,
                    }
                )

    return pd.DataFrame(
        rows
    )


def calculate_confusion_diagnostics(
    predictions,
):

    rows = []

    for exp_num in [2, 3]:

        for model in MODEL_ORDER:

            for modality in MODALITY_ORDER:

                group = predictions[
                    (
                        predictions[
                            "experiment"
                        ]
                        ==
                        exp_num
                    )
                    &
                    (
                        predictions[
                            "model"
                        ]
                        ==
                        model
                    )
                    &
                    (
                        predictions[
                            "modality"
                        ]
                        ==
                        modality
                    )
                ]

                y_true = (
                    group[
                        "condition"
                    ]
                    .to_numpy()
                )

                y_pred = (
                    group[
                        "predicted_label"
                    ]
                    .to_numpy()
                )

                cm = confusion_matrix(
                    y_true,
                    y_pred,
                    labels=LABELS,
                )

                attend_total = int(
                    cm[
                        0,
                        :
                    ].sum()
                )

                distract_total = int(
                    cm[
                        1,
                        :
                    ].sum()
                )

                rows.append(
                    {
                        "experiment":
                            exp_num,

                        "model":
                            model,

                        "modality":
                            modality,

                        "pooled_prediction_rows":
                            int(
                                len(group)
                            ),

                        "attend_pred_attend":
                            int(
                                cm[
                                    0,
                                    0
                                ]
                            ),

                        "attend_pred_distract":
                            int(
                                cm[
                                    0,
                                    1
                                ]
                            ),

                        "distract_pred_attend":
                            int(
                                cm[
                                    1,
                                    0
                                ]
                            ),

                        "distract_pred_distract":
                            int(
                                cm[
                                    1,
                                    1
                                ]
                            ),

                        "pooled_attend_recall":
                            float(
                                cm[
                                    0,
                                    0
                                ]
                                /
                                attend_total
                            ),

                        "pooled_distract_recall":
                            float(
                                cm[
                                    1,
                                    1
                                ]
                                /
                                distract_total
                            ),
                    }
                )

    return pd.DataFrame(
        rows
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Phase 6G primary metric aggregation "
            "from frozen outer-test predictions. "
            "Computes participant-level balanced "
            "accuracy and macro-F1, participant-mean "
            "summaries with 95% percentile "
            "participant-bootstrap CIs, and "
            "descriptive pooled confusion diagnostics. "
            "No modality inference or hypothesis testing."
        )
    )

    parser.add_argument(
        "--svm-pred",
        required=True,
        help=(
            "Phase 6D SVM "
            "outer-predictions CSV"
        ),
    )

    parser.add_argument(
        "--rf-pred",
        required=True,
        help=(
            "Phase 6E Random Forest "
            "outer-predictions CSV"
        ),
    )

    parser.add_argument(
        "--knn-pred",
        required=True,
        help=(
            "Phase 6F kNN "
            "outer-predictions CSV"
        ),
    )

    parser.add_argument(
        "--outdir",
        required=True,
        help=(
            "Phase 6G output directory"
        ),
    )

    args = parser.parse_args()

    started_utc = (
        utc_now_iso()
    )

    start_time = (
        time.perf_counter()
    )

    input_paths = {
        "SVM":
            Path(
                args.svm_pred
            ),

        "Random Forest":
            Path(
                args.rf_pred
            ),

        "kNN":
            Path(
                args.knn_pred
            ),
    }

    outdir = Path(
        args.outdir
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    input_hashes = {
        model:
            sha256_file(
                path
            )
        for model, path
        in input_paths.items()
    }

    model_frames = {
        model:
            load_prediction_file(
                path,
                model,
            )
        for model, path
        in input_paths.items()
    }

    # -------------------------------------------------
    # Validate frozen prediction inputs before metrics.
    # -------------------------------------------------

    for (
        model,
        df,
    ) in model_frames.items():

        if len(df) != 1392:
            raise RuntimeError(
                f"{model}: expected "
                "exactly 1392 "
                "outer predictions."
            )

        if (
            set(
                df[
                    "experiment"
                ].unique()
            )
            !=
            {2, 3}
        ):
            raise RuntimeError(
                f"{model}: experiment "
                "IDs changed."
            )

        if (
            set(
                df[
                    "modality"
                ].unique()
            )
            !=
            set(
                MODALITY_ORDER
            )
        ):
            raise RuntimeError(
                f"{model}: modality "
                "set changed."
            )

        if (
            set(
                df[
                    "condition"
                ].unique()
            )
            !=
            set(
                LABELS
            )
        ):
            raise RuntimeError(
                f"{model}: true "
                "labels changed."
            )

        if not (
            set(
                df[
                    "predicted_label"
                ].unique()
            )
            .issubset(
                set(
                    LABELS
                )
            )
        ):
            raise RuntimeError(
                f"{model}: unexpected "
                "predicted label."
            )

        if (
            df[
                "participant_id"
            ]
            .ne(
                df[
                    "outer_test_participant"
                ]
            )
            .any()
        ):
            raise RuntimeError(
                f"{model}: prediction "
                "not attached to "
                "held-out participant."
            )

        if (
            df
            .duplicated(
                OBSERVATION_KEY
            )
            .any()
        ):
            raise RuntimeError(
                f"{model}: duplicate "
                "outer prediction "
                "observation key."
            )

        for exp_num in [2, 3]:

            for modality in MODALITY_ORDER:

                group = df[
                    (
                        df[
                            "experiment"
                        ]
                        ==
                        exp_num
                    )
                    &
                    (
                        df[
                            "modality"
                        ]
                        ==
                        modality
                    )
                ]

                if (
                    len(group)
                    !=
                    EXPECTED[
                        exp_num
                    ][
                        "rows_per_modality"
                    ]
                ):
                    raise RuntimeError(
                        f"{model}, "
                        f"Experiment "
                        f"{exp_num}, "
                        f"{modality}: "
                        "unexpected "
                        "row count."
                    )

                if (
                    group[
                        "participant_id"
                    ]
                    .nunique()
                    !=
                    EXPECTED[
                        exp_num
                    ][
                        "participants"
                    ]
                ):
                    raise RuntimeError(
                        f"{model}, "
                        f"Experiment "
                        f"{exp_num}, "
                        f"{modality}: "
                        "unexpected "
                        "participant count."
                    )

    reference_keys = set(
        map(
            tuple,
            model_frames[
                "SVM"
            ][
                OBSERVATION_KEY
            ]
            .itertuples(
                index=False,
                name=None,
            ),
        )
    )

    cross_model_alignment_ok = True

    for model in [
        "Random Forest",
        "kNN",
    ]:

        keys = set(
            map(
                tuple,
                model_frames[
                    model
                ][
                    OBSERVATION_KEY
                ]
                .itertuples(
                    index=False,
                    name=None,
                ),
            )
        )

        if keys != reference_keys:
            cross_model_alignment_ok = False
            break

    if not cross_model_alignment_ok:
        raise RuntimeError(
            "Model prediction files "
            "do not contain exactly "
            "the same frozen "
            "observation keys."
        )

    predictions = pd.concat(
        [
            model_frames[
                model
            ]
            for model
            in MODEL_ORDER
        ],
        ignore_index=True,
    )

    participant_df = (
        calculate_participant_metrics(
            predictions
        )
    )

    performance_df = (
        calculate_performance_summary(
            participant_df
        )
    )

    confusion_df = (
        calculate_confusion_diagnostics(
            predictions
        )
    )

    expected_participant_rows = (
        (25 + 18)
        * 3
        * 3
    )

    participant_group_counts_ok = True
    trial_structure_ok = True

    for exp_num in [2, 3]:

        for model in MODEL_ORDER:

            for modality in MODALITY_ORDER:

                group = participant_df[
                    (
                        participant_df[
                            "experiment"
                        ]
                        ==
                        exp_num
                    )
                    &
                    (
                        participant_df[
                            "model"
                        ]
                        ==
                        model
                    )
                    &
                    (
                        participant_df[
                            "modality"
                        ]
                        ==
                        modality
                    )
                ]

                if (
                    len(group)
                    !=
                    EXPECTED[
                        exp_num
                    ][
                        "participants"
                    ]
                ):
                    participant_group_counts_ok = False

                counts = dict(
                    zip(
                        group[
                            "participant_id"
                        ],
                        group[
                            "n_trials"
                        ],
                    )
                )

                if exp_num == 2:

                    if (
                        set(
                            counts.values()
                        )
                        !=
                        {10}
                    ):
                        trial_structure_ok = False

                else:

                    if (
                        counts.get(
                            "sub-17"
                        )
                        !=
                        10
                    ):
                        trial_structure_ok = False

                    other_counts = [
                        count
                        for participant, count
                        in counts.items()
                        if participant
                        !=
                        "sub-17"
                    ]

                    if (
                        len(
                            other_counts
                        )
                        !=
                        17
                        or
                        set(
                            other_counts
                        )
                        !=
                        {12}
                    ):
                        trial_structure_ok = False

    metric_columns = [
        "attend_recall",
        "distract_recall",
        "balanced_accuracy",
        "macro_f1",
    ]

    metric_values = (
        participant_df[
            metric_columns
        ]
        .to_numpy(
            dtype=float
        )
    )

    participant_metrics_valid = bool(
        np.isfinite(
            metric_values
        ).all()
        and
        (
            metric_values
            >=
            0.0
        ).all()
        and
        (
            metric_values
            <=
            1.0
        ).all()
    )

    ba_identity_ok = bool(
        np.allclose(
            participant_df[
                "balanced_accuracy"
            ]
            .to_numpy(
                dtype=float
            ),
            (
                participant_df[
                    "attend_recall"
                ]
                .to_numpy(
                    dtype=float
                )
                +
                participant_df[
                    "distract_recall"
                ]
                .to_numpy(
                    dtype=float
                )
            )
            /
            2.0,
            rtol=0.0,
            atol=1e-12,
        )
    )

    summary_n_ok = True

    for _, row in (
        performance_df
        .iterrows()
    ):

        if (
            int(
                row[
                    "n_participants"
                ]
            )
            !=
            EXPECTED[
                int(
                    row[
                        "experiment"
                    ]
                )
            ][
                "participants"
            ]
        ):
            summary_n_ok = False
            break

    ci_columns = [
        "balanced_accuracy_ci95_low",
        "balanced_accuracy_ci95_high",
        "macro_f1_ci95_low",
        "macro_f1_ci95_high",
    ]

    ci_values = (
        performance_df[
            ci_columns
        ]
        .to_numpy(
            dtype=float
        )
    )

    bootstrap_ci_valid = bool(
        np.isfinite(
            ci_values
        ).all()
        and
        (
            ci_values
            >=
            0.0
        ).all()
        and
        (
            ci_values
            <=
            1.0
        ).all()
    )

    confusion_valid = True

    for _, row in (
        confusion_df
        .iterrows()
    ):

        exp_num = int(
            row[
                "experiment"
            ]
        )

        count_sum = (
            int(
                row[
                    "attend_pred_attend"
                ]
            )
            +
            int(
                row[
                    "attend_pred_distract"
                ]
            )
            +
            int(
                row[
                    "distract_pred_attend"
                ]
            )
            +
            int(
                row[
                    "distract_pred_distract"
                ]
            )
        )

        if (
            count_sum
            !=
            EXPECTED[
                exp_num
            ][
                "rows_per_modality"
            ]
        ):
            confusion_valid = False
            break

        if (
            int(
                row[
                    "pooled_prediction_rows"
                ]
            )
            !=
            EXPECTED[
                exp_num
            ][
                "rows_per_modality"
            ]
        ):
            confusion_valid = False
            break

    checks = [
        (
            "Each model contributes "
            "exactly 1392 frozen "
            "outer predictions",

            all(
                len(df) == 1392
                for df
                in model_frames.values()
            ),
        ),

        (
            "All files contain only "
            "Experiments 2/3 and "
            "EEG, ECG, EEG+ECG",

            all(
                set(
                    df[
                        "experiment"
                    ].unique()
                )
                ==
                {2, 3}
                and
                set(
                    df[
                        "modality"
                    ].unique()
                )
                ==
                set(
                    MODALITY_ORDER
                )
                for df
                in model_frames.values()
            ),
        ),

        (
            "No duplicate "
            "outer-prediction "
            "observation keys",

            all(
                not df
                .duplicated(
                    OBSERVATION_KEY
                )
                .any()
                for df
                in model_frames.values()
            ),
        ),

        (
            "SVM, Random Forest, "
            "and kNN prediction keys "
            "align exactly",

            cross_model_alignment_ok,
        ),

        (
            "Every prediction belongs "
            "to its held-out participant",

            all(
                df[
                    "participant_id"
                ]
                .eq(
                    df[
                        "outer_test_participant"
                    ]
                )
                .all()
                for df
                in model_frames.values()
            ),
        ),

        (
            "Frozen participant and "
            "prediction-row counts "
            "hold in every group",

            participant_group_counts_ok,
        ),

        (
            "Held-out trial structure "
            "matches frozen Exp2/Exp3 "
            "cohorts",

            trial_structure_ok,
        ),

        (
            "Exactly 387 participant-level "
            "metric rows produced",

            len(
                participant_df
            )
            ==
            expected_participant_rows,
        ),

        (
            "Participant balanced accuracy "
            "equals mean Attend/Distract recall",

            ba_identity_ok,
        ),

        (
            "Participant recalls, "
            "balanced accuracy, and macro-F1 "
            "are finite and within [0,1]",

            participant_metrics_valid,
        ),

        (
            "Exactly 18 primary "
            "performance-summary rows produced",

            len(
                performance_df
            )
            ==
            18,
        ),

        (
            "Every summary uses the "
            "correct participant N",

            summary_n_ok,
        ),

        (
            "All 95% participant-bootstrap "
            "CI bounds are finite "
            "and within [0,1]",

            bootstrap_ci_valid,
        ),

        (
            "Exactly 18 pooled "
            "confusion/class-recall "
            "diagnostic rows produced",

            (
                len(
                    confusion_df
                )
                ==
                18
                and
                confusion_valid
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

    participant_df.to_csv(
        outdir
        /
        "phase6g_participant_metrics.csv",
        index=False,
    )

    performance_df.to_csv(
        outdir
        /
        "phase6g_performance_summary.csv",
        index=False,
    )

    confusion_df.to_csv(
        outdir
        /
        "phase6g_confusion_diagnostics.csv",
        index=False,
    )

    finished_utc = (
        utc_now_iso()
    )

    elapsed_seconds = (
        time.perf_counter()
        -
        start_time
    )

    run_manifest = {
        "phase":
            "6G — Primary Metric Aggregation",

        "gate":
            gate,

        "input_prediction_hashes":
            input_hashes,

        "models":
            MODEL_ORDER,

        "modalities":
            MODALITY_ORDER,

        "experiments":
            [
                2,
                3,
            ],

        "metrics": {
            "balanced_accuracy":
                (
                    "mean of participant "
                    "Attend recall and "
                    "Distract recall"
                ),

            "macro_f1":
                (
                    "unweighted mean of "
                    "class-specific F1 "
                    "for Attend and Distract"
                ),

            "evaluation_level":
                (
                    "compute metrics for "
                    "each held-out participant "
                    "first, then arithmetic "
                    "mean across participants"
                ),
        },

        "bootstrap": {
            "method":
                (
                    "percentile "
                    "participant bootstrap"
                ),

            "confidence_level":
                0.95,

            "resamples":
                BOOTSTRAP_RESAMPLES,

            "seed":
                BOOTSTRAP_SEED,

            "numpy_percentile_method":
                "linear",

            "rng":
                (
                    "numpy.random."
                    "default_rng"
                ),

            "group_order":
                (
                    "Experiment 2 then 3; "
                    "SVM, Random Forest, kNN; "
                    "EEG, ECG, EEG+ECG"
                ),
        },

        "descriptive_diagnostics":
            (
                "pooled outer-prediction "
                "confusion counts and "
                "class-specific recall only"
            ),

        "modality_inference_performed":
            False,

        "wilcoxon_tests_performed":
            False,

        "holm_correction_performed":
            False,

        "model_ranking_performed":
            False,

        "started_utc":
            started_utc,

        "finished_utc":
            finished_utc,

        "elapsed_seconds":
            float(
                elapsed_seconds
            ),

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

    with (
        outdir
        /
        "phase6g_run_manifest.json"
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
        (
            "PHASE 6G — "
            "PRIMARY METRIC AGGREGATION"
        ),

        (
            "Participant-level balanced "
            "accuracy and macro-F1 | "
            "95% participant-bootstrap CIs"
        ),

        (
            "No modality hypothesis tests, "
            "Wilcoxon tests, Holm correction, "
            "or model ranking in this phase"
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
            else
            "FAIL"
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
                "FINAL PHASE 6G GATE: "
                f"{gate}"
            ),

            (
                "Participant metrics: "
                f"{outdir / 'phase6g_participant_metrics.csv'}"
            ),

            (
                "Performance summary: "
                f"{outdir / 'phase6g_performance_summary.csv'}"
            ),

            (
                "Confusion diagnostics: "
                f"{outdir / 'phase6g_confusion_diagnostics.csv'}"
            ),

            (
                "Run manifest: "
                f"{outdir / 'phase6g_run_manifest.json'}"
            ),

            (
                "Do not continue to Phase 6H "
                "unless the final gate is PASS "
                "and outputs are reviewed."
            ),
        ]
    )

    report_txt = (
        "\n".join(
            lines
        )
        +
        "\n"
    )

    (
        outdir
        /
        "phase6g_validation_report.txt"
    ).write_text(
        report_txt,
        encoding="utf-8",
    )

    print(
        report_txt
    )


if __name__ == "__main__":
    main()