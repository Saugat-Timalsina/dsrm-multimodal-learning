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

# Used only for Wilcoxon ranking so tiny floating-point
# artifacts such as 1e-16 are treated as numerical zero.
WILCOXON_ROUND_DECIMALS = 12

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

METRICS = [
    "balanced_accuracy",
    "macro_f1",
]

CONTRASTS = [
    (
        "EEG+ECG_minus_EEG",
        "EEG",
    ),
    (
        "EEG+ECG_minus_ECG",
        "ECG",
    ),
]

EXPECTED_N = {
    2: 25,
    3: 18,
}

REQUIRED_COLUMNS = [
    "experiment",
    "model",
    "modality",
    "participant_id",
    "balanced_accuracy",
    "macro_f1",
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


def paired_bootstrap_ci(
    differences,
):
    """
    95% percentile bootstrap CI for the
    mean participant-paired difference.

    A fresh RNG initialized with seed 2026
    is used for each prespecified contrast.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    n = len(
        differences
    )

    rng = np.random.default_rng(
        SEED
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

    bootstrap_means = (
        differences[
            bootstrap_indices
        ]
        .mean(
            axis=1
        )
    )

    low, high = np.percentile(
        bootstrap_means,
        [
            2.5,
            97.5,
        ],
        method="linear",
    )

    return (
        float(low),
        float(high),
    )


def holm_adjust(
    p_values,
):
    """
    Holm step-down multiplicity adjustment.
    """

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    m = len(
        p_values
    )

    # Stable ordering makes equal-p handling
    # deterministic.
    order = np.argsort(
        p_values,
        kind="mergesort",
    )

    sorted_p = (
        p_values[
            order
        ]
    )

    multipliers = (
        m
        -
        np.arange(m)
    )

    raw_adjusted = (
        sorted_p
        *
        multipliers
    )

    # Holm adjusted p-values must be
    # monotonically non-decreasing in
    # sorted raw-p order.
    adjusted_sorted = (
        np.maximum.accumulate(
            raw_adjusted
        )
    )

    adjusted_sorted = np.clip(
        adjusted_sorted,
        0.0,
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


def run_wilcoxon(
    differences,
):
    """
    Two-sided Wilcoxon signed-rank test.

    Differences are rounded to 12 decimals
    only for ranking/zero detection to avoid
    floating-point pseudo-differences.

    Effect sizes and bootstrap CIs continue
    to use the original unrounded values.
    """

    test_differences = np.round(
        np.asarray(
            differences,
            dtype=float,
        ),
        WILCOXON_ROUND_DECIMALS,
    )

    zero_count = int(
        np.sum(
            test_differences
            ==
            0.0
        )
    )

    # Degenerate edge case:
    # if all participant differences are zero,
    # there is no evidence of a signed shift.
    if np.all(
        test_differences
        ==
        0.0
    ):
        return {
            "statistic":
                0.0,

            "p_value":
                1.0,

            "zero_differences":
                zero_count,

            "all_zero":
                True,
        }

    result = wilcoxon(
        test_differences,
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

        "p_value":
            float(
                result.pvalue
            ),

        "zero_differences":
            zero_count,

        "all_zero":
            False,
    }


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Phase 6H prespecified modality "
            "inference using frozen Phase 6G "
            "participant-level metrics. "
            "Computes EEG+ECG-minus-EEG and "
            "EEG+ECG-minus-ECG paired effects, "
            "paired bootstrap CIs, two-sided "
            "Wilcoxon signed-rank tests, and "
            "Holm correction within each "
            "experiment. No model ranking."
        )
    )

    parser.add_argument(
        "--participant-metrics",
        required=True,
        help=(
            "Phase 6G participant-level "
            "metric CSV"
        ),
    )

    parser.add_argument(
        "--outdir",
        required=True,
        help=(
            "Phase 6H output directory"
        ),
    )

    args = parser.parse_args()

    started_utc = utc_now_iso()

    start_time = (
        time.perf_counter()
    )

    input_path = Path(
        args.participant_metrics
    )

    outdir = Path(
        args.outdir
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    input_hash = (
        sha256_file(
            input_path
        )
    )

    df = pd.read_csv(
        input_path
    )

    missing = [
        col
        for col
        in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise RuntimeError(
            "Missing required Phase 6G "
            f"columns: {missing}"
        )

    df = df.copy()

    df["experiment"] = (
        df[
            "experiment"
        ]
        .astype(int)
    )

    for col in [
        "model",
        "modality",
        "participant_id",
    ]:
        df[col] = (
            df[col]
            .astype(str)
        )

    # -------------------------------------------------
    # Validate frozen Phase 6G input.
    # -------------------------------------------------

    if len(df) != 387:
        raise RuntimeError(
            "Expected exactly 387 "
            "participant-level metric rows."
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
            "Unexpected experiment IDs."
        )

    if (
        set(
            df[
                "model"
            ].unique()
        )
        !=
        set(
            MODEL_ORDER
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
            MODALITY_ORDER
        )
    ):
        raise RuntimeError(
            "Unexpected modality set."
        )

    if (
        df
        .duplicated(
            [
                "experiment",
                "model",
                "modality",
                "participant_id",
            ]
        )
        .any()
    ):
        raise RuntimeError(
            "Duplicate participant-level "
            "metric records detected."
        )

    metric_values = (
        df[
            METRICS
        ]
        .to_numpy(
            dtype=float
        )
    )

    if not (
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
    ):
        raise RuntimeError(
            "Participant metrics must be "
            "finite and within [0,1]."
        )

    participant_sets_match = (
        True
    )

    summary_rows = []
    delta_rows = []

    # -------------------------------------------------
    # Prespecified paired modality contrasts.
    # -------------------------------------------------

    for exp_num in [2, 3]:

        for model in MODEL_ORDER:

            model_df = df[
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
                        "model"
                    ]
                    ==
                    model
                )
            ].copy()

            participant_sets = {
                modality:
                    set(
                        model_df[
                            model_df[
                                "modality"
                            ]
                            ==
                            modality
                        ][
                            "participant_id"
                        ]
                    )
                for modality
                in MODALITY_ORDER
            }

            expected_n = (
                EXPECTED_N[
                    exp_num
                ]
            )

            if not (
                len(
                    participant_sets[
                        "EEG"
                    ]
                )
                ==
                expected_n
                and
                participant_sets[
                    "EEG"
                ]
                ==
                participant_sets[
                    "ECG"
                ]
                ==
                participant_sets[
                    "EEG+ECG"
                ]
            ):
                participant_sets_match = (
                    False
                )

                raise RuntimeError(
                    f"Experiment {exp_num}, "
                    f"{model}: participant "
                    "sets do not align across "
                    "modalities."
                )

            fused = (
                model_df[
                    model_df[
                        "modality"
                    ]
                    ==
                    "EEG+ECG"
                ]
                .set_index(
                    "participant_id"
                )
            )

            for metric in METRICS:

                for (
                    contrast_name,
                    comparator_modality,
                ) in CONTRASTS:

                    comparator = (
                        model_df[
                            model_df[
                                "modality"
                            ]
                            ==
                            comparator_modality
                        ]
                        .set_index(
                            "participant_id"
                        )
                    )

                    participant_ids = sorted(
                        participant_sets[
                            "EEG+ECG"
                        ]
                    )

                    fused_values = (
                        fused.loc[
                            participant_ids,
                            metric,
                        ]
                        .to_numpy(
                            dtype=float
                        )
                    )

                    comparator_values = (
                        comparator.loc[
                            participant_ids,
                            metric,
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

                    (
                        ci_low,
                        ci_high,
                    ) = paired_bootstrap_ci(
                        differences
                    )

                    wilcoxon_result = (
                        run_wilcoxon(
                            differences
                        )
                    )

                    mean_difference = float(
                        differences.mean()
                    )

                    summary_rows.append(
                        {
                            "experiment":
                                exp_num,

                            "model":
                                model,

                            "metric":
                                metric,

                            "contrast":
                                contrast_name,

                            "fused_modality":
                                "EEG+ECG",

                            "comparator_modality":
                                comparator_modality,

                            "n_participants":
                                int(
                                    len(
                                        participant_ids
                                    )
                                ),

                            "mean_paired_difference":
                                mean_difference,

                            "mean_paired_difference_percentage_points":
                                float(
                                    mean_difference
                                    *
                                    100.0
                                ),

                            "paired_ci95_low":
                                ci_low,

                            "paired_ci95_high":
                                ci_high,

                            "paired_ci95_low_percentage_points":
                                float(
                                    ci_low
                                    *
                                    100.0
                                ),

                            "paired_ci95_high_percentage_points":
                                float(
                                    ci_high
                                    *
                                    100.0
                                ),

                            "wilcoxon_statistic":
                                wilcoxon_result[
                                    "statistic"
                                ],

                            "wilcoxon_p_unadjusted":
                                wilcoxon_result[
                                    "p_value"
                                ],

                            "wilcoxon_zero_differences":
                                wilcoxon_result[
                                    "zero_differences"
                                ],

                            "wilcoxon_all_zero":
                                wilcoxon_result[
                                    "all_zero"
                                ],
                        }
                    )

                    rounded_differences = (
                        np.round(
                            differences,
                            WILCOXON_ROUND_DECIMALS,
                        )
                    )

                    for (
                        participant_id,
                        fused_value,
                        comparator_value,
                        difference,
                        rounded_difference,
                    ) in zip(
                        participant_ids,
                        fused_values,
                        comparator_values,
                        differences,
                        rounded_differences,
                    ):

                        delta_rows.append(
                            {
                                "experiment":
                                    exp_num,

                                "model":
                                    model,

                                "metric":
                                    metric,

                                "contrast":
                                    contrast_name,

                                "participant_id":
                                    participant_id,

                                "fused_value":
                                    float(
                                        fused_value
                                    ),

                                "comparator_value":
                                    float(
                                        comparator_value
                                    ),

                                "paired_difference":
                                    float(
                                        difference
                                    ),

                                "wilcoxon_difference_rounded_12dp":
                                    float(
                                        rounded_difference
                                    ),
                            }
                        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    delta_df = pd.DataFrame(
        delta_rows
    )

    # -------------------------------------------------
    # Holm correction:
    # 12 planned tests within each experiment.
    # -------------------------------------------------

    summary_df[
        "wilcoxon_p_holm"
    ] = np.nan

    for exp_num in [2, 3]:

        mask = (
            summary_df[
                "experiment"
            ]
            ==
            exp_num
        )

        raw_p = (
            summary_df.loc[
                mask,
                "wilcoxon_p_unadjusted",
            ]
            .to_numpy(
                dtype=float
            )
        )

        if len(raw_p) != 12:
            raise RuntimeError(
                f"Experiment {exp_num} "
                "does not contain exactly "
                "12 planned tests."
            )

        adjusted = (
            holm_adjust(
                raw_p
            )
        )

        summary_df.loc[
            mask,
            "wilcoxon_p_holm",
        ] = adjusted

    summary_df[
        "holm_reject_0_05"
    ] = (
        summary_df[
            "wilcoxon_p_holm"
        ]
        <
        ALPHA
    )

    summary_df[
        "difference_direction"
    ] = np.where(
        summary_df[
            "mean_paired_difference"
        ]
        >
        0.0,
        "fusion_higher",
        np.where(
            summary_df[
                "mean_paired_difference"
            ]
            <
            0.0,
            "fusion_lower",
            "no_mean_difference",
        ),
    )

    # -------------------------------------------------
    # Validation checks.
    # -------------------------------------------------

    expected_delta_rows = (
        25 * 12
        +
        18 * 12
    )

    expected_summary_rows = 24

    correct_n = True

    for _, row in (
        summary_df.iterrows()
    ):

        if (
            int(
                row[
                    "n_participants"
                ]
            )
            !=
            EXPECTED_N[
                int(
                    row[
                        "experiment"
                    ]
                )
            ]
        ):
            correct_n = False
            break

    effect_columns = [
        "mean_paired_difference",
        "paired_ci95_low",
        "paired_ci95_high",
    ]

    effects = (
        summary_df[
            effect_columns
        ]
        .to_numpy(
            dtype=float
        )
    )

    effects_valid = bool(
        np.isfinite(
            effects
        ).all()
        and
        (
            effects
            >=
            -1.0
        ).all()
        and
        (
            effects
            <=
            1.0
        ).all()
    )

    p_columns = [
        "wilcoxon_p_unadjusted",
        "wilcoxon_p_holm",
    ]

    p_values = (
        summary_df[
            p_columns
        ]
        .to_numpy(
            dtype=float
        )
    )

    p_values_valid = bool(
        np.isfinite(
            p_values
        ).all()
        and
        (
            p_values
            >=
            0.0
        ).all()
        and
        (
            p_values
            <=
            1.0
        ).all()
    )

    holm_not_smaller = bool(
        (
            summary_df[
                "wilcoxon_p_holm"
            ]
            +
            1e-15
            >=
            summary_df[
                "wilcoxon_p_unadjusted"
            ]
        )
        .all()
    )

    no_unplanned_contrast = bool(
        set(
            summary_df[
                "contrast"
            ].unique()
        )
        ==
        {
            "EEG+ECG_minus_EEG",
            "EEG+ECG_minus_ECG",
        }
    )

    tests_per_experiment_ok = bool(
        (
            summary_df
            .groupby(
                "experiment"
            )
            .size()
            ==
            12
        )
        .all()
    )

    checks = [
        (
            "Phase 6G input contains "
            "exactly 387 participant-level "
            "metric rows",

            len(df)
            ==
            387,
        ),

        (
            "Input contains only frozen "
            "Experiments 2/3, models, "
            "and modalities",

            (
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
                        "model"
                    ].unique()
                )
                ==
                set(
                    MODEL_ORDER
                )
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
            ),
        ),

        (
            "Participant sets align exactly "
            "across EEG, ECG, and EEG+ECG",

            participant_sets_match,
        ),

        (
            "Exactly 516 participant-paired "
            "difference rows produced",

            len(
                delta_df
            )
            ==
            expected_delta_rows,
        ),

        (
            "Exactly 24 prespecified "
            "contrast-summary rows produced",

            len(
                summary_df
            )
            ==
            expected_summary_rows,
        ),

        (
            "Exactly 12 inferential tests "
            "are present per experiment",

            tests_per_experiment_ok,
        ),

        (
            "Only EEG+ECG-minus-EEG and "
            "EEG+ECG-minus-ECG contrasts "
            "were tested",

            no_unplanned_contrast,
        ),

        (
            "Every contrast uses the "
            "correct participant N",

            correct_n,
        ),

        (
            "Paired mean differences and "
            "95% bootstrap CIs are finite "
            "and within [-1,1]",

            effects_valid,
        ),

        (
            "Wilcoxon raw and Holm-adjusted "
            "p-values are finite and "
            "within [0,1]",

            p_values_valid,
        ),

        (
            "Holm-adjusted p-values are "
            "never smaller than their "
            "unadjusted p-values",

            holm_not_smaller,
        ),

        (
            "No EEG-versus-ECG primary "
            "hypothesis test was performed",

            not (
                summary_df[
                    "contrast"
                ]
                .astype(str)
                .str.contains(
                    "EEG_minus_ECG"
                )
                .any()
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

    delta_df.to_csv(
        outdir
        /
        "phase6h_participant_deltas.csv",
        index=False,
    )

    summary_df.to_csv(
        outdir
        /
        "phase6h_modality_contrasts.csv",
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

    manifest = {
        "phase":
            (
                "6H — Prespecified "
                "Modality Inference"
            ),

        "gate":
            gate,

        "input_participant_metrics_sha256":
            input_hash,

        "experiments":
            [
                2,
                3,
            ],

        "models":
            MODEL_ORDER,

        "metrics":
            METRICS,

        "prespecified_contrasts":
            [
                "EEG+ECG_minus_EEG",
                "EEG+ECG_minus_ECG",
            ],

        "contrast_direction":
            (
                "positive means EEG+ECG "
                "has higher participant-level "
                "metric than comparator"
            ),

        "paired_bootstrap": {
            "method":
                (
                    "percentile bootstrap "
                    "of participant-paired "
                    "differences"
                ),

            "confidence_level":
                0.95,

            "resamples":
                BOOTSTRAP_RESAMPLES,

            "seed":
                SEED,

            "rng":
                (
                    "fresh numpy.random."
                    "default_rng(seed=2026) "
                    "for each contrast"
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
                WILCOXON_ROUND_DECIMALS,

            "rounding_scope":
                (
                    "Wilcoxon ranking and "
                    "zero detection only; "
                    "unrounded differences "
                    "used for effect sizes "
                    "and bootstrap CIs"
                ),
        },

        "multiplicity": {
            "method":
                "Holm",

            "family":
                (
                    "12 planned tests "
                    "within each experiment"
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

    with (
        outdir
        /
        "phase6h_run_manifest.json"
    ).open(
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
            "PHASE 6H — PRESPECIFIED "
            "MODALITY INFERENCE"
        ),

        (
            "EEG+ECG minus EEG and "
            "EEG+ECG minus ECG | "
            "participant-paired analysis"
        ),

        (
            "Paired bootstrap CIs | "
            "two-sided Wilcoxon | "
            "Holm correction within experiment"
        ),

        (
            "No EEG-vs-ECG primary test "
            "and no model ranking"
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
                "FINAL PHASE 6H GATE: "
                f"{gate}"
            ),

            (
                "Participant deltas: "
                f"{outdir / 'phase6h_participant_deltas.csv'}"
            ),

            (
                "Modality contrasts: "
                f"{outdir / 'phase6h_modality_contrasts.csv'}"
            ),

            (
                "Run manifest: "
                f"{outdir / 'phase6h_run_manifest.json'}"
            ),

            (
                "Do not continue to "
                "Phase 6I unless the "
                "final gate is PASS "
                "and outputs are reviewed."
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
        "phase6h_validation_report.txt"
    ).write_text(
        report_text,
        encoding="utf-8",
    )

    print(
        report_text
    )


if __name__ == "__main__":
    main()