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


SEED = 2026
BOOTSTRAP_RESAMPLES = 10_000

EXPECTED_POOLED_SHA256 = (
    "29064d0c1bfa196c8a1a5d5913b0bf4c7418b408f4a032506b80a040db0f8289"
)

EXPECTED_GROUPS = 43
EXPECTED_ROWS_PER_MODEL = 1392
EXPECTED_MODALITIES = {
    "EEG",
    "ECG",
    "EEG+ECG",
}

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


def utc_now_iso():
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path):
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


def participant_metrics(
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


def percentile_bootstrap_ci(
    values,
    bootstrap_indices,
):
    values = np.asarray(
        values,
        dtype=float,
    )

    bootstrap_means = (
        values[
            bootstrap_indices
        ]
        .mean(axis=1)
    )

    lower = float(
        np.quantile(
            bootstrap_means,
            0.025,
        )
    )

    upper = float(
        np.quantile(
            bootstrap_means,
            0.975,
        )
    )

    return lower, upper


def load_manifest(
    path: Path,
    expected_phase_text: str,
):
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        manifest = json.load(f)

    if manifest.get("gate") != "PASS":
        raise RuntimeError(
            f"{path.name} gate is not PASS."
        )

    if not manifest.get(
        "secondary_analysis",
        False,
    ):
        raise RuntimeError(
            f"{path.name} is not marked "
            "as secondary analysis."
        )

    if (
        manifest.get(
            "pooled_input_sha256"
        )
        !=
        EXPECTED_POOLED_SHA256
    ):
        raise RuntimeError(
            f"{path.name} does not reference "
            "the locked pooled input."
        )

    if (
        int(
            manifest.get(
                "group_count",
                -1,
            )
        )
        !=
        EXPECTED_GROUPS
    ):
        raise RuntimeError(
            f"{path.name} has an unexpected "
            "qualified-group count."
        )

    if (
        expected_phase_text.lower()
        not in
        str(
            manifest.get(
                "phase",
                ""
            )
        ).lower()
    ):
        raise RuntimeError(
            f"Unexpected phase/model manifest: "
            f"{path.name}"
        )

    if (
        manifest.get(
            "research_performance_aggregation_performed",
            True,
        )
        is not False
    ):
        raise RuntimeError(
            f"{path.name} indicates performance "
            "aggregation occurred before Phase 6J-5."
        )

    return manifest


def validate_prediction_file(
    df: pd.DataFrame,
    model_name: str,
):
    required = {
        "modality",
        "outer_fold_id",
        "outer_test_group",
        "pooled_group_id",
        "participant_id",
        "source_experiment",
        "session",
        "condition",
        "trial",
        "predicted_label",
    }

    missing = sorted(
        required.difference(
            df.columns
        )
    )

    if missing:
        raise RuntimeError(
            f"{model_name}: missing prediction "
            f"columns {missing}"
        )

    if len(df) != EXPECTED_ROWS_PER_MODEL:
        raise RuntimeError(
            f"{model_name}: expected "
            f"{EXPECTED_ROWS_PER_MODEL} prediction "
            f"rows, found {len(df)}."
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
            f"{model_name}: expected "
            f"{EXPECTED_GROUPS} pooled groups."
        )

    if (
        set(
            df[
                "modality"
            ].unique()
        )
        !=
        EXPECTED_MODALITIES
    ):
        raise RuntimeError(
            f"{model_name}: unexpected "
            "modality set."
        )

    if not (
        set(
            df[
                "condition"
            ].unique()
        )
        <=
        {
            "Attend",
            "Distract",
        }
    ):
        raise RuntimeError(
            f"{model_name}: invalid true labels."
        )

    if not (
        set(
            df[
                "predicted_label"
            ].unique()
        )
        <=
        {
            "Attend",
            "Distract",
        }
    ):
        raise RuntimeError(
            f"{model_name}: invalid predictions."
        )

    if not (
        df[
            "outer_test_group"
        ]
        .astype(str)
        .eq(
            df[
                "pooled_group_id"
            ]
            .astype(str)
        )
        .all()
    ):
        raise RuntimeError(
            f"{model_name}: outer-test group "
            "does not match prediction group."
        )

    duplicate_key = [
        "modality",
        "pooled_group_id",
        "session",
        "condition",
        "trial",
    ]

    if df.duplicated(
        duplicate_key
    ).any():
        raise RuntimeError(
            f"{model_name}: duplicate "
            "prediction keys detected."
        )


def observation_signature(
    df: pd.DataFrame,
):
    cols = [
        "modality",
        "pooled_group_id",
        "participant_id",
        "source_experiment",
        "session",
        "condition",
        "trial",
    ]

    return (
        df[
            cols
        ]
        .sort_values(
            cols
        )
        .reset_index(
            drop=True
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Phase 6J secondary pooled "
            "participant-level metric aggregation "
            "and bootstrap confidence intervals. "
            "No model fitting."
        )
    )

    parser.add_argument(
        "--svm-pred",
        required=True,
    )

    parser.add_argument(
        "--svm-manifest",
        required=True,
    )

    parser.add_argument(
        "--rf-pred",
        required=True,
    )

    parser.add_argument(
        "--rf-manifest",
        required=True,
    )

    parser.add_argument(
        "--knn-pred",
        required=True,
    )

    parser.add_argument(
        "--knn-manifest",
        required=True,
    )

    parser.add_argument(
        "--outdir",
        required=True,
    )

    args = parser.parse_args()

    started_utc = utc_now_iso()
    start_time = time.perf_counter()

    outdir = Path(
        args.outdir
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = {
        "SVM": {
            "prediction":
                Path(
                    args.svm_pred
                ),
            "manifest":
                Path(
                    args.svm_manifest
                ),
        },

        "Random Forest": {
            "prediction":
                Path(
                    args.rf_pred
                ),
            "manifest":
                Path(
                    args.rf_manifest
                ),
        },

        "kNN": {
            "prediction":
                Path(
                    args.knn_pred
                ),
            "manifest":
                Path(
                    args.knn_manifest
                ),
        },
    }

    expected_manifest_text = {
        "SVM": "SVM",
        "Random Forest": "Random Forest",
        "kNN": "kNN",
    }

    manifests = {}
    prediction_frames = {}
    prediction_hashes = {}

    for model in MODEL_ORDER:
        manifest_path = (
            paths[
                model
            ][
                "manifest"
            ]
        )

        prediction_path = (
            paths[
                model
            ][
                "prediction"
            ]
        )

        manifests[
            model
        ] = load_manifest(
            manifest_path,
            expected_manifest_text[
                model
            ],
        )

        df = pd.read_csv(
            prediction_path
        )

        for col in [
            "modality",
            "outer_test_group",
            "pooled_group_id",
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

        df[
            "source_experiment"
        ] = (
            df[
                "source_experiment"
            ]
            .astype(int)
        )

        validate_prediction_file(
            df,
            model,
        )

        prediction_frames[
            model
        ] = df

        prediction_hashes[
            model
        ] = sha256_file(
            prediction_path
        )

    # -------------------------------------------------
    # Verify all three models evaluated exactly the
    # same pooled observations.
    # -------------------------------------------------

    svm_signature = (
        observation_signature(
            prediction_frames[
                "SVM"
            ]
        )
    )

    for model in [
        "Random Forest",
        "kNN",
    ]:
        signature = (
            observation_signature(
                prediction_frames[
                    model
                ]
            )
        )

        if not svm_signature.equals(
            signature
        ):
            raise RuntimeError(
                f"{model} predictions do not "
                "cover exactly the same pooled "
                "observations as SVM."
            )

    # -------------------------------------------------
    # Fixed qualified-group order.
    # -------------------------------------------------

    pooled_groups = sorted(
        prediction_frames[
            "SVM"
        ][
            "pooled_group_id"
        ]
        .unique()
    )

    if len(
        pooled_groups
    ) != EXPECTED_GROUPS:
        raise RuntimeError(
            "Unexpected number of pooled groups."
        )

    # -------------------------------------------------
    # Participant-level performance.
    # -------------------------------------------------

    participant_rows = []

    for model in MODEL_ORDER:
        model_df = (
            prediction_frames[
                model
            ]
        )

        for modality in MODALITY_ORDER:
            modality_df = (
                model_df[
                    model_df[
                        "modality"
                    ]
                    ==
                    modality
                ]
                .copy()
            )

            for group_id in pooled_groups:
                group_df = (
                    modality_df[
                        modality_df[
                            "pooled_group_id"
                        ]
                        ==
                        group_id
                    ]
                    .copy()
                )

                if group_df.empty:
                    raise RuntimeError(
                        f"Missing group {group_id} "
                        f"for {model}/{modality}."
                    )

                if (
                    group_df[
                        "condition"
                    ]
                    .nunique()
                    !=
                    2
                ):
                    raise RuntimeError(
                        f"{model}/{modality}/"
                        f"{group_id} does not contain "
                        "both Attend and Distract."
                    )

                ba, macro_f1 = (
                    participant_metrics(
                        group_df[
                            "condition"
                        ].to_numpy(),
                        group_df[
                            "predicted_label"
                        ].to_numpy(),
                    )
                )

                participant_rows.append(
                    {
                        "model":
                            model,

                        "modality":
                            modality,

                        "pooled_group_id":
                            group_id,

                        "participant_id":
                            str(
                                group_df[
                                    "participant_id"
                                ].iloc[0]
                            ),

                        "source_experiment":
                            int(
                                group_df[
                                    "source_experiment"
                                ].iloc[0]
                            ),

                        "n_trials":
                            int(
                                len(
                                    group_df
                                )
                            ),

                        "n_attend":
                            int(
                                (
                                    group_df[
                                        "condition"
                                    ]
                                    ==
                                    "Attend"
                                )
                                .sum()
                            ),

                        "n_distract":
                            int(
                                (
                                    group_df[
                                        "condition"
                                    ]
                                    ==
                                    "Distract"
                                )
                                .sum()
                            ),

                        "balanced_accuracy":
                            ba,

                        "macro_f1":
                            macro_f1,
                    }
                )

    participant_df = pd.DataFrame(
        participant_rows
    )

    # -------------------------------------------------
    # One fixed participant-bootstrap resampling plan.
    #
    # Every bootstrap replicate samples 43 qualified
    # groups with replacement.
    # -------------------------------------------------

    rng = np.random.default_rng(
        SEED
    )

    bootstrap_indices = (
        rng.integers(
            low=0,
            high=EXPECTED_GROUPS,
            size=(
                BOOTSTRAP_RESAMPLES,
                EXPECTED_GROUPS,
            ),
        )
    )

    # -------------------------------------------------
    # Summary means + 95% percentile bootstrap CIs.
    # -------------------------------------------------

    summary_rows = []

    for model in MODEL_ORDER:
        for modality in MODALITY_ORDER:
            subset = (
                participant_df[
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
                .set_index(
                    "pooled_group_id"
                )
                .loc[
                    pooled_groups
                ]
                .reset_index()
            )

            if len(
                subset
            ) != EXPECTED_GROUPS:
                raise RuntimeError(
                    f"{model}/{modality}: "
                    "participant metric count changed."
                )

            ba_values = (
                subset[
                    "balanced_accuracy"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            f1_values = (
                subset[
                    "macro_f1"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            ba_mean = float(
                np.mean(
                    ba_values
                )
            )

            f1_mean = float(
                np.mean(
                    f1_values
                )
            )

            (
                ba_ci_low,
                ba_ci_high,
            ) = percentile_bootstrap_ci(
                ba_values,
                bootstrap_indices,
            )

            (
                f1_ci_low,
                f1_ci_high,
            ) = percentile_bootstrap_ci(
                f1_values,
                bootstrap_indices,
            )

            summary_rows.append(
                {
                    "model":
                        model,

                    "modality":
                        modality,

                    "group_n":
                        EXPECTED_GROUPS,

                    "balanced_accuracy_mean":
                        ba_mean,

                    "balanced_accuracy_ci95_low":
                        ba_ci_low,

                    "balanced_accuracy_ci95_high":
                        ba_ci_high,

                    "macro_f1_mean":
                        f1_mean,

                    "macro_f1_ci95_low":
                        f1_ci_low,

                    "macro_f1_ci95_high":
                        f1_ci_high,

                    "bootstrap_resamples":
                        BOOTSTRAP_RESAMPLES,

                    "bootstrap_seed":
                        SEED,

                    "analysis_level":
                        (
                            "experiment-qualified "
                            "participant group"
                        ),

                    "analysis_scope":
                        (
                            "secondary pooled robustness"
                        ),
                }
            )

    summary_df = pd.DataFrame(
        summary_rows
    )

    # -------------------------------------------------
    # Descriptive pooled confusion matrices and
    # class-specific recalls.
    # These are diagnostics only and do NOT replace
    # participant-level primary metrics.
    # -------------------------------------------------

    confusion_rows = []

    for model in MODEL_ORDER:
        model_df = (
            prediction_frames[
                model
            ]
        )

        for modality in MODALITY_ORDER:
            subset = (
                model_df[
                    model_df[
                        "modality"
                    ]
                    ==
                    modality
                ]
            )

            cm = confusion_matrix(
                subset[
                    "condition"
                ],
                subset[
                    "predicted_label"
                ],
                labels=[
                    "Attend",
                    "Distract",
                ],
            )

            attend_correct = int(
                cm[0, 0]
            )

            attend_as_distract = int(
                cm[0, 1]
            )

            distract_as_attend = int(
                cm[1, 0]
            )

            distract_correct = int(
                cm[1, 1]
            )

            attend_total = (
                attend_correct
                +
                attend_as_distract
            )

            distract_total = (
                distract_correct
                +
                distract_as_attend
            )

            attend_recall = (
                attend_correct
                /
                attend_total
            )

            distract_recall = (
                distract_correct
                /
                distract_total
            )

            confusion_rows.append(
                {
                    "model":
                        model,

                    "modality":
                        modality,

                    "attend_true_attend_pred":
                        attend_correct,

                    "attend_true_distract_pred":
                        attend_as_distract,

                    "distract_true_attend_pred":
                        distract_as_attend,

                    "distract_true_distract_pred":
                        distract_correct,

                    "attend_recall":
                        float(
                            attend_recall
                        ),

                    "distract_recall":
                        float(
                            distract_recall
                        ),

                    "diagnostic_only":
                        True,
                }
            )

    confusion_df = pd.DataFrame(
        confusion_rows
    )

    # -------------------------------------------------
    # Validation.
    # -------------------------------------------------

    combo_counts = (
        participant_df
        .groupby(
            [
                "model",
                "modality",
            ]
        )
        .size()
    )

    metrics_finite = bool(
        np.isfinite(
            participant_df[
                [
                    "balanced_accuracy",
                    "macro_f1",
                ]
            ]
            .to_numpy(
                dtype=float
            )
        )
        .all()
    )

    metrics_in_range = bool(
        participant_df[
            "balanced_accuracy"
        ]
        .between(
            0.0,
            1.0,
        )
        .all()

        and

        participant_df[
            "macro_f1"
        ]
        .between(
            0.0,
            1.0,
        )
        .all()
    )

    summary_values_finite = bool(
        np.isfinite(
            summary_df[
                [
                    "balanced_accuracy_mean",
                    "balanced_accuracy_ci95_low",
                    "balanced_accuracy_ci95_high",
                    "macro_f1_mean",
                    "macro_f1_ci95_low",
                    "macro_f1_ci95_high",
                ]
            ]
            .to_numpy(
                dtype=float
            )
        )
        .all()
    )

    means_inside_ci = bool(
        (
            summary_df[
                "balanced_accuracy_mean"
            ]
            >=
            summary_df[
                "balanced_accuracy_ci95_low"
            ]
        )
        .all()

        and

        (
            summary_df[
                "balanced_accuracy_mean"
            ]
            <=
            summary_df[
                "balanced_accuracy_ci95_high"
            ]
        )
        .all()

        and

        (
            summary_df[
                "macro_f1_mean"
            ]
            >=
            summary_df[
                "macro_f1_ci95_low"
            ]
        )
        .all()

        and

        (
            summary_df[
                "macro_f1_mean"
            ]
            <=
            summary_df[
                "macro_f1_ci95_high"
            ]
        )
        .all()
    )

    checks = [
        (
            "All three pooled model manifests "
            "have PASS gates",
            all(
                manifests[
                    model
                ][
                    "gate"
                ]
                ==
                "PASS"
                for model
                in MODEL_ORDER
            ),
        ),

        (
            "All three model manifests reference "
            "the locked pooled SHA-256",
            all(
                manifests[
                    model
                ][
                    "pooled_input_sha256"
                ]
                ==
                EXPECTED_POOLED_SHA256
                for model
                in MODEL_ORDER
            ),
        ),

        (
            "Each model contributes exactly "
            "1392 outer predictions",
            all(
                len(
                    prediction_frames[
                        model
                    ]
                )
                ==
                EXPECTED_ROWS_PER_MODEL
                for model
                in MODEL_ORDER
            ),
        ),

        (
            "All three models cover exactly "
            "the same pooled observations",
            all(
                svm_signature.equals(
                    observation_signature(
                        prediction_frames[
                            model
                        ]
                    )
                )
                for model
                in [
                    "Random Forest",
                    "kNN",
                ]
            ),
        ),

        (
            "Exactly 43 experiment-qualified "
            "participant groups are present",
            len(
                pooled_groups
            )
            ==
            EXPECTED_GROUPS,
        ),

        (
            "Exactly 387 participant-level "
            "model-modality records were computed",
            len(
                participant_df
            )
            ==
            (
                EXPECTED_GROUPS
                *
                len(
                    MODEL_ORDER
                )
                *
                len(
                    MODALITY_ORDER
                )
            ),
        ),

        (
            "Every model-modality combination "
            "contains exactly 43 participant metrics",
            bool(
                combo_counts
                .eq(
                    EXPECTED_GROUPS
                )
                .all()
            ),
        ),

        (
            "Exactly 9 pooled performance-summary "
            "rows were generated",
            len(
                summary_df
            )
            ==
            (
                len(
                    MODEL_ORDER
                )
                *
                len(
                    MODALITY_ORDER
                )
            ),
        ),

        (
            "All participant-level metrics are "
            "finite and within [0,1]",
            (
                metrics_finite
                and
                metrics_in_range
            ),
        ),

        (
            "All summary metrics and confidence "
            "limits are finite",
            summary_values_finite,
        ),

        (
            "Every reported performance mean lies "
            "within its 95% bootstrap CI",
            means_inside_ci,
        ),

        (
            "Bootstrap specification is exactly "
            "10,000 participant-group resamples "
            "with seed 2026",
            (
                BOOTSTRAP_RESAMPLES
                ==
                10_000
                and
                SEED
                ==
                2026
                and
                bootstrap_indices.shape
                ==
                (
                    10_000,
                    EXPECTED_GROUPS,
                )
            ),
        ),

        (
            "Exactly 9 descriptive pooled confusion "
            "diagnostic rows were generated",
            len(
                confusion_df
            )
            ==
            (
                len(
                    MODEL_ORDER
                )
                *
                len(
                    MODALITY_ORDER
                )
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

    # -------------------------------------------------
    # Save outputs.
    # -------------------------------------------------

    participant_path = (
        outdir
        /
        "phase6j_participant_metrics.csv"
    )

    summary_path = (
        outdir
        /
        "phase6j_performance_summary.csv"
    )

    confusion_path = (
        outdir
        /
        "phase6j_confusion_diagnostics.csv"
    )

    participant_df.to_csv(
        participant_path,
        index=False,
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    confusion_df.to_csv(
        confusion_path,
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
                "6J — Secondary Pooled Robustness "
                "| Participant Metrics and Bootstrap CIs"
            ),

        "gate":
            gate,

        "secondary_analysis":
            True,

        "pooled_input_sha256":
            EXPECTED_POOLED_SHA256,

        "grouping":
            (
                "43 experiment-qualified "
                "participant groups"
            ),

        "cross_experiment_identity_status":
            (
                "UNRESOLVED_FROM_AVAILABLE_RECORD"
            ),

        "cross_experiment_identity_limitation":
            (
                "Matching raw participant IDs appear "
                "in both experiments, but available "
                "records do not establish whether "
                "they denote the same or different "
                "people. Potential same-person leakage "
                "across experiment-qualified groups "
                "cannot be ruled out."
            ),

        "input_prediction_sha256": {
            model:
                prediction_hashes[
                    model
                ]
            for model
            in MODEL_ORDER
        },

        "models":
            MODEL_ORDER,

        "modalities":
            MODALITY_ORDER,

        "metrics": [
            "balanced_accuracy",
            "macro_f1",
        ],

        "evaluation_level":
            (
                "held-out experiment-qualified "
                "participant group"
            ),

        "aggregation":
            (
                "arithmetic mean across 43 "
                "participant groups; equal group weight"
            ),

        "bootstrap": {
            "method":
                (
                    "percentile bootstrap of "
                    "participant-group means"
                ),

            "resamples":
                BOOTSTRAP_RESAMPLES,

            "seed":
                SEED,

            "confidence_level":
                0.95,

            "resampling_unit":
                (
                    "experiment-qualified "
                    "participant group"
                ),
        },

        "confusion_matrices":
            (
                "descriptive pooled outer-prediction "
                "diagnostics only; do not replace "
                "participant-level metrics"
            ),

        "model_ranking_performed":
            False,

        "statistical_modality_testing_performed":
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
        "phase6j_metrics_manifest.json"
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

    report_lines = [
        (
            "PHASE 6J — SECONDARY POOLED ROBUSTNESS "
            "| PARTICIPANT METRICS + BOOTSTRAP CIs"
        ),
        (
            "43 experiment-qualified participant groups"
        ),
        (
            "Balanced accuracy + macro-F1 | "
            "10,000-resample participant bootstrap | "
            "seed 2026"
        ),
        (
            "SECONDARY ANALYSIS ONLY"
        ),
        (
            "Cross-experiment raw identity remains "
            "unresolved and is retained as a limitation"
        ),
        "=" * 72,
    ]

    for index, (name, ok) in enumerate(
        checks,
        start=1,
    ):
        status = (
            "PASS"
            if ok
            else
            "FAIL"
        )

        report_lines.append(
            f"[{status:<10}] "
            f"{index:>2}. "
            f"{name}"
        )

    report_lines.extend(
        [
            "=" * 72,
            (
                "FINAL POOLED METRICS GATE: "
                f"{gate}"
            ),
            (
                "Participant metrics: "
                f"{participant_path}"
            ),
            (
                "Performance summary: "
                f"{summary_path}"
            ),
            (
                "Confusion diagnostics: "
                f"{confusion_path}"
            ),
            (
                "Manifest: "
                f"{manifest_path}"
            ),
            (
                "Do not continue to pooled modality "
                "inference until this gate is PASS "
                "and outputs are independently reviewed."
            ),
        ]
    )

    report_text = (
        "\n".join(
            report_lines
        )
        +
        "\n"
    )

    report_path = (
        outdir
        /
        "phase6j_metrics_validation_report.txt"
    )

    report_path.write_text(
        report_text,
        encoding="utf-8",
    )

    print(
        report_text
    )


if __name__ == "__main__":
    main()