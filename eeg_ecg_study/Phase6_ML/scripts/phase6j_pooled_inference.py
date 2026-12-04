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
import scipy
from scipy.stats import wilcoxon


SEED = 2026
BOOTSTRAP_RESAMPLES = 10_000
ALPHA = 0.05
EXPECTED_GROUPS = 43

EXPECTED_MODELS = [
    "SVM",
    "Random Forest",
    "kNN",
]

EXPECTED_MODALITIES = [
    "EEG",
    "ECG",
    "EEG+ECG",
]

EXPECTED_METRICS = [
    "balanced_accuracy",
    "macro_f1",
]

CONTRASTS = [
    {
        "contrast": "EEG+ECG_minus_EEG",
        "fused": "EEG+ECG",
        "comparator": "EEG",
    },
    {
        "contrast": "EEG+ECG_minus_ECG",
        "fused": "EEG+ECG",
        "comparator": "ECG",
    },
]


def utc_now_iso():
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def paired_bootstrap_ci(differences):
    """
    Frozen Phase 6H-compatible paired bootstrap:
    - participant-group paired differences
    - fresh RNG seed=2026 for each contrast
    - 10,000 resamples
    - percentile 95% CI
    """

    values = np.asarray(
        differences,
        dtype=float,
    )

    rng = np.random.default_rng(
        SEED
    )

    indices = rng.integers(
        low=0,
        high=len(values),
        size=(
            BOOTSTRAP_RESAMPLES,
            len(values),
        ),
    )

    bootstrap_means = (
        values[indices]
        .mean(axis=1)
    )

    lower = float(
        np.percentile(
            bootstrap_means,
            2.5,
            method="linear",
        )
    )

    upper = float(
        np.percentile(
            bootstrap_means,
            97.5,
            method="linear",
        )
    )

    return lower, upper


def run_wilcoxon(differences):
    """
    Match frozen Phase 6H settings:

    - two-sided
    - zero_method='wilcox'
    - correction=False
    - method='auto'
    - round to 12 decimals only for
      Wilcoxon ranking/zero detection
    - unrounded values remain used for
      effect sizes and bootstrap CIs
    """

    rounded = np.round(
        np.asarray(
            differences,
            dtype=float,
        ),
        decimals=12,
    )

    nonzero_count = int(
        np.count_nonzero(
            rounded
        )
    )

    zero_count = int(
        len(rounded)
        -
        nonzero_count
    )

    if nonzero_count == 0:
        return {
            "statistic": 0.0,
            "raw_p": 1.0,
            "zero_difference_count":
                zero_count,
            "nonzero_difference_count":
                nonzero_count,
        }

    result = wilcoxon(
        rounded,
        zero_method="wilcox",
        correction=False,
        alternative="two-sided",
        method="auto",
    )

    return {
        "statistic":
            float(
                result.statistic
            ),

        "raw_p":
            float(
                result.pvalue
            ),

        "zero_difference_count":
            zero_count,

        "nonzero_difference_count":
            nonzero_count,
    }


def holm_adjust(p_values):
    """
    Holm step-down multiplicity adjustment.

    Input:
        raw p-values

    Output:
        Holm-adjusted p-values in the
        original input order.
    """

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    m = len(
        p_values
    )

    order = np.argsort(
        p_values,
        kind="stable",
    )

    sorted_p = (
        p_values[
            order
        ]
    )

    adjusted_sorted = np.empty(
        m,
        dtype=float,
    )

    running_max = 0.0

    for i, p in enumerate(
        sorted_p
    ):
        adjusted_candidate = (
            (m - i)
            *
            p
        )

        running_max = max(
            running_max,
            adjusted_candidate,
        )

        adjusted_sorted[i] = min(
            running_max,
            1.0,
        )

    adjusted = np.empty(
        m,
        dtype=float,
    )

    adjusted[
        order
    ] = adjusted_sorted

    return adjusted


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Phase 6J secondary pooled modality "
            "inference using participant-paired "
            "fused-minus-unimodal contrasts. "
            "No model fitting."
        )
    )

    parser.add_argument(
        "--participant-metrics",
        required=True,
        help=(
            "Phase 6J-5 participant-level "
            "metric CSV"
        ),
    )

    parser.add_argument(
        "--metrics-manifest",
        required=True,
        help=(
            "Phase 6J-5 metrics manifest JSON"
        ),
    )

    parser.add_argument(
        "--outdir",
        required=True,
        help=(
            "Phase 6J pooled-inference "
            "output directory"
        ),
    )

    args = parser.parse_args()

    started_utc = utc_now_iso()
    start_time = time.perf_counter()

    metrics_path = Path(
        args.participant_metrics
    )

    manifest_path = Path(
        args.metrics_manifest
    )

    outdir = Path(
        args.outdir
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_sha256 = sha256_file(
        metrics_path
    )

    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        metrics_manifest = json.load(
            f
        )

    # -------------------------------------------------
    # Gate the input from Phase 6J-5.
    # -------------------------------------------------

    if (
        metrics_manifest.get(
            "gate"
        )
        !=
        "PASS"
    ):
        raise RuntimeError(
            "Phase 6J-5 metrics gate "
            "is not PASS."
        )

    if not metrics_manifest.get(
        "secondary_analysis",
        False,
    ):
        raise RuntimeError(
            "Metrics manifest is not "
            "marked secondary."
        )

    if (
        metrics_manifest.get(
            "grouping"
        )
        !=
        "43 experiment-qualified participant groups"
    ):
        raise RuntimeError(
            "Unexpected pooled grouping."
        )

    if (
        metrics_manifest.get(
            "cross_experiment_identity_status"
        )
        !=
        "UNRESOLVED_FROM_AVAILABLE_RECORD"
    ):
        raise RuntimeError(
            "Cross-experiment identity "
            "status changed."
        )

    # -------------------------------------------------
    # Load participant-level metrics.
    # -------------------------------------------------

    df = pd.read_csv(
        metrics_path
    )

    required_columns = {
        "model",
        "modality",
        "pooled_group_id",
        "participant_id",
        "source_experiment",
        "balanced_accuracy",
        "macro_f1",
    }

    missing = sorted(
        required_columns.difference(
            df.columns
        )
    )

    if missing:
        raise RuntimeError(
            f"Missing participant metric "
            f"columns: {missing}"
        )

    for col in [
        "model",
        "modality",
        "pooled_group_id",
        "participant_id",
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

    # -------------------------------------------------
    # Input validation.
    # -------------------------------------------------

    if len(df) != 387:
        raise RuntimeError(
            "Expected exactly 387 "
            "participant metric rows."
        )

    if (
        set(
            df[
                "model"
            ].unique()
        )
        !=
        set(
            EXPECTED_MODELS
        )
    ):
        raise RuntimeError(
            "Unexpected model set."
        )

    if (
        set(
            df[
                "modality"
            ].unique()
        )
        !=
        set(
            EXPECTED_MODALITIES
        )
    ):
        raise RuntimeError(
            "Unexpected modality set."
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
            "Expected 43 pooled groups."
        )

    metric_values = (
        df[
            EXPECTED_METRICS
        ]
        .to_numpy(
            dtype=float
        )
    )

    if not np.isfinite(
        metric_values
    ).all():
        raise RuntimeError(
            "Non-finite participant metrics."
        )

    if not (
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
    ):
        raise RuntimeError(
            "Participant metric values "
            "outside [0,1]."
        )

    # -------------------------------------------------
    # Confirm exact participant alignment across
    # EEG, ECG, and EEG+ECG.
    # -------------------------------------------------

    participant_alignment_ok = True

    for model in EXPECTED_MODELS:
        modality_sets = []

        for modality in EXPECTED_MODALITIES:
            subset = (
                df[
                    (
                        df[
                            "model"
                        ]
                        ==
                        model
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
            )

            modality_sets.append(
                set(
                    subset[
                        "pooled_group_id"
                    ]
                )
            )

        if not (
            modality_sets[0]
            ==
            modality_sets[1]
            ==
            modality_sets[2]
        ):
            participant_alignment_ok = False

    if not participant_alignment_ok:
        raise RuntimeError(
            "Participant sets do not "
            "align across modalities."
        )

    # -------------------------------------------------
    # Participant-paired deltas and inferential
    # contrast summaries.
    # -------------------------------------------------

    delta_rows = []
    summary_rows = []

    for model in EXPECTED_MODELS:

        model_df = (
            df[
                df[
                    "model"
                ]
                ==
                model
            ]
            .copy()
        )

        pooled_groups = sorted(
            model_df[
                "pooled_group_id"
            ]
            .unique()
        )

        if (
            len(
                pooled_groups
            )
            !=
            EXPECTED_GROUPS
        ):
            raise RuntimeError(
                f"{model}: expected "
                "43 paired groups."
            )

        metadata = (
            model_df[
                [
                    "pooled_group_id",
                    "participant_id",
                    "source_experiment",
                ]
            ]
            .drop_duplicates()
        )

        metadata_counts = (
            metadata[
                "pooled_group_id"
            ]
            .value_counts()
        )

        if not metadata_counts.eq(
            1
        ).all():
            raise RuntimeError(
                f"{model}: inconsistent "
                "participant metadata."
            )

        metadata = (
            metadata
            .set_index(
                "pooled_group_id"
            )
            .loc[
                pooled_groups
            ]
        )

        for metric in EXPECTED_METRICS:

            wide = (
                model_df
                .pivot(
                    index="pooled_group_id",
                    columns="modality",
                    values=metric,
                )
                .loc[
                    pooled_groups
                ]
            )

            if (
                wide.isna()
                .any()
                .any()
            ):
                raise RuntimeError(
                    f"{model}/{metric}: "
                    "missing paired values."
                )

            if (
                set(
                    wide.columns
                )
                !=
                set(
                    EXPECTED_MODALITIES
                )
            ):
                raise RuntimeError(
                    f"{model}/{metric}: "
                    "unexpected modality columns."
                )

            for contrast_spec in CONTRASTS:

                contrast_name = (
                    contrast_spec[
                        "contrast"
                    ]
                )

                fused_modality = (
                    contrast_spec[
                        "fused"
                    ]
                )

                comparator = (
                    contrast_spec[
                        "comparator"
                    ]
                )

                fused_values = (
                    wide[
                        fused_modality
                    ]
                    .to_numpy(
                        dtype=float
                    )
                )

                comparator_values = (
                    wide[
                        comparator
                    ]
                    .to_numpy(
                        dtype=float
                    )
                )

                differences = (
                    fused_values
                    -
                    comparator_values
                )

                mean_difference = float(
                    np.mean(
                        differences
                    )
                )

                (
                    ci_low,
                    ci_high,
                ) = paired_bootstrap_ci(
                    differences
                )

                wilcox = run_wilcoxon(
                    differences
                )

                for i, group_id in enumerate(
                    pooled_groups
                ):
                    delta_rows.append(
                        {
                            "model":
                                model,

                            "metric":
                                metric,

                            "contrast":
                                contrast_name,

                            "fused_modality":
                                fused_modality,

                            "comparator_modality":
                                comparator,

                            "pooled_group_id":
                                group_id,

                            "participant_id":
                                str(
                                    metadata.loc[
                                        group_id,
                                        "participant_id",
                                    ]
                                ),

                            "source_experiment":
                                int(
                                    metadata.loc[
                                        group_id,
                                        "source_experiment",
                                    ]
                                ),

                            "fused_value":
                                float(
                                    fused_values[i]
                                ),

                            "comparator_value":
                                float(
                                    comparator_values[i]
                                ),

                            "paired_difference":
                                float(
                                    differences[i]
                                ),
                        }
                    )

                summary_rows.append(
                    {
                        "model":
                            model,

                        "metric":
                            metric,

                        "contrast":
                            contrast_name,

                        "fused_modality":
                            fused_modality,

                        "comparator_modality":
                            comparator,

                        "group_n":
                            EXPECTED_GROUPS,

                        "mean_paired_difference":
                            mean_difference,

                        "mean_paired_difference_percentage_points":
                            (
                                mean_difference
                                *
                                100.0
                            ),

                        "ci95_low":
                            ci_low,

                        "ci95_high":
                            ci_high,

                        "wilcoxon_statistic":
                            wilcox[
                                "statistic"
                            ],

                        "wilcoxon_raw_p":
                            wilcox[
                                "raw_p"
                            ],

                        "zero_difference_count":
                            wilcox[
                                "zero_difference_count"
                            ],

                        "nonzero_difference_count":
                            wilcox[
                                "nonzero_difference_count"
                            ],

                        "bootstrap_resamples":
                            BOOTSTRAP_RESAMPLES,

                        "bootstrap_seed":
                            SEED,

                        "analysis_scope":
                            (
                                "secondary pooled robustness"
                            ),
                    }
                )

    delta_df = pd.DataFrame(
        delta_rows
    )

    summary_df = pd.DataFrame(
        summary_rows
    )

    # -------------------------------------------------
    # Holm correction over one pooled family of
    # 12 prespecified tests:
    #
    # 3 models
    # x 2 metrics
    # x 2 fused-vs-unimodal contrasts
    # = 12 tests
    # -------------------------------------------------

    if len(
        summary_df
    ) != 12:
        raise RuntimeError(
            "Expected exactly 12 pooled "
            "inferential tests."
        )

    adjusted_p = holm_adjust(
        summary_df[
            "wilcoxon_raw_p"
        ]
        .to_numpy(
            dtype=float
        )
    )

    summary_df[
        "holm_adjusted_p"
    ] = adjusted_p

    summary_df[
        "holm_reject_alpha_0_05"
    ] = (
        summary_df[
            "holm_adjusted_p"
        ]
        <
        ALPHA
    )

    summary_df[
        "contrast_direction"
    ] = (
        "positive means EEG+ECG has "
        "higher participant-level metric "
        "than comparator"
    )

    # -------------------------------------------------
    # Validation.
    # -------------------------------------------------

    expected_delta_rows = (
        EXPECTED_GROUPS
        *
        len(
            EXPECTED_MODELS
        )
        *
        len(
            EXPECTED_METRICS
        )
        *
        len(
            CONTRASTS
        )
    )

    deltas_finite = bool(
        np.isfinite(
            delta_df[
                "paired_difference"
            ]
            .to_numpy(
                dtype=float
            )
        )
        .all()
    )

    summary_numeric = (
        summary_df[
            [
                "mean_paired_difference",
                "ci95_low",
                "ci95_high",
                "wilcoxon_statistic",
                "wilcoxon_raw_p",
                "holm_adjusted_p",
            ]
        ]
        .to_numpy(
            dtype=float
        )
    )

    summary_finite = bool(
        np.isfinite(
            summary_numeric
        )
        .all()
    )

    p_values_valid = bool(
        summary_df[
            "wilcoxon_raw_p"
        ]
        .between(
            0.0,
            1.0,
        )
        .all()

        and

        summary_df[
            "holm_adjusted_p"
        ]
        .between(
            0.0,
            1.0,
        )
        .all()
    )

    # CORRECTED BOOLEAN CHECK
    holm_not_smaller = bool(
        (
            (
                summary_df[
                    "holm_adjusted_p"
                ]
                +
                1e-15
            )
            >=
            summary_df[
                "wilcoxon_raw_p"
            ]
        ).all()
    )

    ci_order_valid = bool(
        (
            summary_df[
                "ci95_low"
            ]
            <=
            summary_df[
                "ci95_high"
            ]
        )
        .all()
    )

    effects_in_range = bool(
        summary_df[
            "mean_paired_difference"
        ]
        .between(
            -1.0,
            1.0,
        )
        .all()

        and

        summary_df[
            "ci95_low"
        ]
        .between(
            -1.0,
            1.0,
        )
        .all()

        and

        summary_df[
            "ci95_high"
        ]
        .between(
            -1.0,
            1.0,
        )
        .all()
    )

    ci_valid = bool(
        ci_order_valid
        and
        effects_in_range
    )

    contrast_counts = (
        delta_df
        .groupby(
            [
                "model",
                "metric",
                "contrast",
            ]
        )
        .size()
    )

    only_prespecified_contrasts = (
        set(
            summary_df[
                "contrast"
            ]
        )
        ==
        {
            "EEG+ECG_minus_EEG",
            "EEG+ECG_minus_ECG",
        }
    )

    no_eeg_vs_ecg_test = bool(
        not (
            (
                (
                    summary_df[
                        "fused_modality"
                    ]
                    ==
                    "EEG"
                )
                &
                (
                    summary_df[
                        "comparator_modality"
                    ]
                    ==
                    "ECG"
                )
            )
            |
            (
                (
                    summary_df[
                        "fused_modality"
                    ]
                    ==
                    "ECG"
                )
                &
                (
                    summary_df[
                        "comparator_modality"
                    ]
                    ==
                    "EEG"
                )
            )
        ).any()
    )

    reject_flags_correct = bool(
        (
            summary_df[
                "holm_reject_alpha_0_05"
            ]
            ==
            (
                summary_df[
                    "holm_adjusted_p"
                ]
                <
                ALPHA
            )
        )
        .all()
    )

    checks = [
        (
            "Phase 6J-5 metrics manifest "
            "gate is PASS",
            metrics_manifest[
                "gate"
            ]
            ==
            "PASS",
        ),

        (
            "Input contains exactly "
            "387 participant-level metric rows",
            len(
                df
            )
            ==
            387,
        ),

        (
            "Input contains exactly "
            "43 experiment-qualified groups",
            df[
                "pooled_group_id"
            ]
            .nunique()
            ==
            EXPECTED_GROUPS,
        ),

        (
            "Participant sets align exactly "
            "across EEG, ECG, and EEG+ECG",
            participant_alignment_ok,
        ),

        (
            "Exactly 516 participant-paired "
            "difference rows were produced",
            len(
                delta_df
            )
            ==
            expected_delta_rows,
        ),

        (
            "Every model-metric-contrast "
            "contains exactly 43 paired groups",
            bool(
                contrast_counts
                .eq(
                    EXPECTED_GROUPS
                )
                .all()
            ),
        ),

        (
            "Exactly 12 prespecified pooled "
            "contrast-summary rows were produced",
            len(
                summary_df
            )
            ==
            12,
        ),

        (
            "Only EEG+ECG-minus-EEG and "
            "EEG+ECG-minus-ECG contrasts "
            "were tested",
            only_prespecified_contrasts,
        ),

        (
            "Participant paired differences "
            "are finite",
            deltas_finite,
        ),

        (
            "Mean differences, bootstrap CIs, "
            "and test statistics are finite",
            summary_finite,
        ),

        (
            "All mean differences and CIs "
            "are within [-1,1]",
            ci_valid,
        ),

        (
            "Wilcoxon raw and Holm-adjusted "
            "p-values are within [0,1]",
            p_values_valid,
        ),

        (
            "Holm-adjusted p-values are never "
            "smaller than raw p-values",
            holm_not_smaller,
        ),

        (
            "Holm correction contains exactly "
            "one pooled family of 12 tests",
            len(
                summary_df
            )
            ==
            12,
        ),

        (
            "Holm rejection flags match "
            "adjusted alpha 0.05",
            reject_flags_correct,
        ),

        (
            "Bootstrap specification is exactly "
            "10,000 paired participant-group "
            "resamples with seed 2026",
            (
                BOOTSTRAP_RESAMPLES
                ==
                10_000
                and
                SEED
                ==
                2026
            ),
        ),

        (
            "No EEG-versus-ECG primary "
            "hypothesis test was performed",
            no_eeg_vs_ecg_test,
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

    delta_path = (
        outdir
        /
        "phase6j_participant_deltas.csv"
    )

    contrast_path = (
        outdir
        /
        "phase6j_modality_contrasts.csv"
    )

    delta_df.to_csv(
        delta_path,
        index=False,
    )

    summary_df.to_csv(
        contrast_path,
        index=False,
    )

    finished_utc = utc_now_iso()

    elapsed_seconds = float(
        time.perf_counter()
        -
        start_time
    )

    run_manifest = {
        "phase":
            (
                "6J — Secondary Pooled Robustness "
                "| Prespecified Modality Inference"
            ),

        "gate":
            gate,

        "secondary_analysis":
            True,

        "input_participant_metrics_sha256":
            metrics_sha256,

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
                "but available records do not "
                "establish whether they denote "
                "the same or different people. "
                "Potential same-person leakage "
                "across experiment-qualified groups "
                "cannot be ruled out."
            ),

        "models":
            EXPECTED_MODELS,

        "metrics":
            EXPECTED_METRICS,

        "prespecified_contrasts": [
            "EEG+ECG_minus_EEG",
            "EEG+ECG_minus_ECG",
        ],

        "contrast_direction":
            (
                "positive means EEG+ECG has "
                "higher participant-level metric "
                "than comparator"
            ),

        "paired_bootstrap": {
            "method":
                (
                    "percentile bootstrap of "
                    "participant-paired differences"
                ),

            "confidence_level":
                0.95,

            "resamples":
                BOOTSTRAP_RESAMPLES,

            "seed":
                SEED,

            "rng":
                (
                    "fresh numpy.random.default_rng"
                    "(seed=2026) for each contrast"
                ),

            "numpy_percentile_method":
                "linear",
        },

        "wilcoxon": {
            "test":
                (
                    "two-sided Wilcoxon "
                    "signed-rank"
                ),

            "zero_method":
                "wilcox",

            "continuity_correction":
                False,

            "method":
                "auto",

            "difference_rounding_decimals":
                12,

            "rounding_scope":
                (
                    "Wilcoxon ranking and zero "
                    "detection only; unrounded "
                    "differences used for effect "
                    "sizes and bootstrap CIs"
                ),
        },

        "multiplicity": {
            "method":
                "Holm",

            "family":
                (
                    "12 planned tests in the "
                    "secondary pooled analysis"
                ),

            "alpha":
                ALPHA,
        },

        "model_ranking_performed":
            False,

        "eeg_vs_ecg_primary_test_performed":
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

            "scipy":
                scipy.__version__,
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

    run_manifest_path = (
        outdir
        /
        "phase6j_inference_manifest.json"
    )

    with run_manifest_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            run_manifest,
            f,
            indent=2,
        )

    report_lines = [
        (
            "PHASE 6J — SECONDARY POOLED ROBUSTNESS "
            "| PRESPECIFIED MODALITY INFERENCE"
        ),

        (
            "EEG+ECG minus EEG and EEG+ECG minus ECG "
            "| participant-group paired analysis"
        ),

        (
            "Paired bootstrap CIs | two-sided "
            "Wilcoxon | Holm correction across "
            "12 pooled tests"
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
                "FINAL POOLED INFERENCE GATE: "
                f"{gate}"
            ),

            (
                "Participant deltas: "
                f"{delta_path}"
            ),

            (
                "Modality contrasts: "
                f"{contrast_path}"
            ),

            (
                "Manifest: "
                f"{run_manifest_path}"
            ),

            (
                "Do not freeze Phase 6J "
                "secondary results until this "
                "gate is PASS and outputs are "
                "independently reviewed."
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
        "phase6j_inference_validation_report.txt"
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