from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXPECTED_POOLED_SHA256 = (
    "29064d0c1bfa196c8a1a5d5913b0bf4c7418b408f4a032506b80a040db0f8289"
)

EXPECTED_GROUPS = 43
EXPECTED_ROWS = 464
EXPECTED_ATTEND = 232
EXPECTED_DISTRACT = 232
EXPECTED_EXP2_ROWS = 250
EXPECTED_EXP3_ROWS = 214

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
    "EEG+ECG_minus_EEG",
    "EEG+ECG_minus_ECG",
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


def read_json(path: Path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def make_metric_figure(
    performance_df: pd.DataFrame,
    metric: str,
    output_png: Path,
    output_pdf: Path,
):
    if metric == "balanced_accuracy":
        mean_col = "balanced_accuracy_mean"
        low_col = "balanced_accuracy_ci95_low"
        high_col = "balanced_accuracy_ci95_high"
        ylabel = "Balanced accuracy"
        title = (
            "Secondary pooled robustness — "
            "Balanced Accuracy"
        )

    elif metric == "macro_f1":
        mean_col = "macro_f1_mean"
        low_col = "macro_f1_ci95_low"
        high_col = "macro_f1_ci95_high"
        ylabel = "Macro-F1"
        title = (
            "Secondary pooled robustness — "
            "Macro-F1"
        )

    else:
        raise ValueError(
            f"Unsupported metric: {metric}"
        )

    fig, ax = plt.subplots(
        figsize=(8, 5.5)
    )

    x_base = np.arange(
        len(MODALITY_ORDER),
        dtype=float,
    )

    offsets = {
        "SVM": -0.18,
        "Random Forest": 0.0,
        "kNN": 0.18,
    }

    for model in MODEL_ORDER:

        subset = (
            performance_df[
                performance_df[
                    "model"
                ]
                ==
                model
            ]
            .set_index(
                "modality"
            )
            .loc[
                MODALITY_ORDER
            ]
            .reset_index()
        )

        means = (
            subset[
                mean_col
            ]
            .to_numpy(
                dtype=float
            )
        )

        lows = (
            subset[
                low_col
            ]
            .to_numpy(
                dtype=float
            )
        )

        highs = (
            subset[
                high_col
            ]
            .to_numpy(
                dtype=float
            )
        )

        yerr = np.vstack(
            [
                means - lows,
                highs - means,
            ]
        )

        ax.errorbar(
            x_base
            +
            offsets[
                model
            ],
            means,
            yerr=yerr,
            marker="o",
            linestyle="none",
            capsize=4,
            label=model,
        )

    ax.set_xticks(
        x_base
    )

    ax.set_xticklabels(
        MODALITY_ORDER
    )

    ax.set_ylim(
        0.0,
        1.0,
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_xlabel(
        "Modality"
    )

    ax.set_title(
        title
    )

    ax.legend(
        title="Model"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    fig.savefig(
        output_png,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output_pdf,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Phase 6J secondary pooled results "
            "reporting and freeze. Generates "
            "Tables A-C, pooled BA/macro-F1 "
            "figures, validation report, and "
            "freeze manifest. No model fitting."
        )
    )

    parser.add_argument(
        "--primary-freeze",
        required=True,
        help=(
            "Phase 6I primary-results "
            "freeze JSON"
        ),
    )

    parser.add_argument(
        "--pooled-input",
        required=True,
        help=(
            "Locked Phase 6J pooled "
            "feature CSV"
        ),
    )

    parser.add_argument(
        "--performance-summary",
        required=True,
        help=(
            "Phase 6J-5 pooled "
            "performance summary CSV"
        ),
    )

    parser.add_argument(
        "--metrics-manifest",
        required=True,
        help=(
            "Phase 6J-5 metrics "
            "manifest JSON"
        ),
    )

    parser.add_argument(
        "--modality-contrasts",
        required=True,
        help=(
            "Phase 6J-6 pooled modality "
            "contrasts CSV"
        ),
    )

    parser.add_argument(
        "--inference-manifest",
        required=True,
        help=(
            "Phase 6J-6 inference "
            "manifest JSON"
        ),
    )

    parser.add_argument(
        "--outdir",
        required=True,
        help=(
            "Secondary pooled reporting "
            "output directory"
        ),
    )

    args = parser.parse_args()

    started_utc = utc_now_iso()
    start_time = time.perf_counter()

    primary_freeze_path = Path(
        args.primary_freeze
    )

    pooled_input_path = Path(
        args.pooled_input
    )

    performance_path = Path(
        args.performance_summary
    )

    metrics_manifest_path = Path(
        args.metrics_manifest
    )

    contrast_path = Path(
        args.modality_contrasts
    )

    inference_manifest_path = Path(
        args.inference_manifest
    )

    outdir = Path(
        args.outdir
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------
    # Load controlling manifests.
    # -------------------------------------------------

    primary_freeze = read_json(
        primary_freeze_path
    )

    metrics_manifest = read_json(
        metrics_manifest_path
    )

    inference_manifest = read_json(
        inference_manifest_path
    )

    # -------------------------------------------------
    # Primary-results freeze must already exist.
    # -------------------------------------------------

    if (
        primary_freeze.get(
            "gate"
        )
        !=
        "PASS"
    ):
        raise RuntimeError(
            "Phase 6I primary freeze "
            "gate is not PASS."
        )

    if (
        primary_freeze.get(
            "freeze_status"
        )
        !=
        "PRIMARY RESULTS FROZEN"
    ):
        raise RuntimeError(
            "Primary results are not "
            "marked frozen."
        )

    if (
        primary_freeze.get(
            "secondary_pooled_analysis_performed"
        )
        is not False
    ):
        raise RuntimeError(
            "Primary freeze record was "
            "unexpectedly modified to include "
            "pooled analysis."
        )

    # -------------------------------------------------
    # Upstream pooled gates.
    # -------------------------------------------------

    if (
        metrics_manifest.get(
            "gate"
        )
        !=
        "PASS"
    ):
        raise RuntimeError(
            "Phase 6J pooled metrics "
            "gate is not PASS."
        )

    if (
        inference_manifest.get(
            "gate"
        )
        !=
        "PASS"
    ):
        raise RuntimeError(
            "Phase 6J pooled inference "
            "gate is not PASS."
        )

    if not metrics_manifest.get(
        "secondary_analysis",
        False,
    ):
        raise RuntimeError(
            "Metrics output is not "
            "marked secondary."
        )

    if not inference_manifest.get(
        "secondary_analysis",
        False,
    ):
        raise RuntimeError(
            "Inference output is not "
            "marked secondary."
        )

    # -------------------------------------------------
    # Verify locked pooled input.
    # -------------------------------------------------

    pooled_hash = sha256_file(
        pooled_input_path
    )

    if (
        pooled_hash
        !=
        EXPECTED_POOLED_SHA256
    ):
        raise RuntimeError(
            "Locked pooled feature-table "
            "SHA-256 mismatch."
        )

    pooled_df = pd.read_csv(
        pooled_input_path
    )

    if (
        len(
            pooled_df
        )
        !=
        EXPECTED_ROWS
    ):
        raise RuntimeError(
            "Pooled row count changed."
        )

    if (
        pooled_df[
            "pooled_group_id"
        ]
        .nunique()
        !=
        EXPECTED_GROUPS
    ):
        raise RuntimeError(
            "Pooled qualified-group "
            "count changed."
        )

    condition_counts = (
        pooled_df[
            "condition"
        ]
        .astype(str)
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

    experiment_counts = (
        pooled_df[
            "source_experiment"
        ]
        .astype(int)
        .value_counts()
        .to_dict()
    )

    if not (
        experiment_counts.get(
            2,
            0,
        )
        ==
        EXPECTED_EXP2_ROWS

        and

        experiment_counts.get(
            3,
            0,
        )
        ==
        EXPECTED_EXP3_ROWS
    ):
        raise RuntimeError(
            "Experiment-specific pooled "
            "row counts changed."
        )

    # -------------------------------------------------
    # Load final result summaries.
    # -------------------------------------------------

    performance_df = pd.read_csv(
        performance_path
    )

    contrasts_df = pd.read_csv(
        contrast_path
    )

    if (
        len(
            performance_df
        )
        !=
        9
    ):
        raise RuntimeError(
            "Expected exactly 9 pooled "
            "performance rows."
        )

    if (
        len(
            contrasts_df
        )
        !=
        12
    ):
        raise RuntimeError(
            "Expected exactly 12 pooled "
            "contrast rows."
        )

    # -------------------------------------------------
    # Validate performance summary.
    # -------------------------------------------------

    if (
        set(
            performance_df[
                "model"
            ]
        )
        !=
        set(
            MODEL_ORDER
        )
    ):
        raise RuntimeError(
            "Unexpected model set in "
            "performance summary."
        )

    if (
        set(
            performance_df[
                "modality"
            ]
        )
        !=
        set(
            MODALITY_ORDER
        )
    ):
        raise RuntimeError(
            "Unexpected modality set in "
            "performance summary."
        )

    combo_counts = (
        performance_df
        .groupby(
            [
                "model",
                "modality",
            ]
        )
        .size()
    )

    if not (
        len(
            combo_counts
        )
        ==
        9
        and
        combo_counts
        .eq(
            1
        )
        .all()
    ):
        raise RuntimeError(
            "Performance table does not "
            "contain exactly one row per "
            "model-modality combination."
        )

    if not (
        performance_df[
            "group_n"
        ]
        .eq(
            EXPECTED_GROUPS
        )
        .all()
    ):
        raise RuntimeError(
            "Performance table group N "
            "is not consistently 43."
        )

    perf_numeric_cols = [
        "balanced_accuracy_mean",
        "balanced_accuracy_ci95_low",
        "balanced_accuracy_ci95_high",
        "macro_f1_mean",
        "macro_f1_ci95_low",
        "macro_f1_ci95_high",
    ]

    perf_values = (
        performance_df[
            perf_numeric_cols
        ]
        .to_numpy(
            dtype=float
        )
    )

    if not (
        np.isfinite(
            perf_values
        )
        .all()
    ):
        raise RuntimeError(
            "Non-finite performance "
            "summary value."
        )

    if not (
        (
            perf_values
            >=
            0.0
        ).all()
        and
        (
            perf_values
            <=
            1.0
        ).all()
    ):
        raise RuntimeError(
            "Performance summary outside "
            "[0,1]."
        )

    if not (
        (
            performance_df[
                "balanced_accuracy_ci95_low"
            ]
            <=
            performance_df[
                "balanced_accuracy_mean"
            ]
        )
        .all()

        and

        (
            performance_df[
                "balanced_accuracy_mean"
            ]
            <=
            performance_df[
                "balanced_accuracy_ci95_high"
            ]
        )
        .all()

        and

        (
            performance_df[
                "macro_f1_ci95_low"
            ]
            <=
            performance_df[
                "macro_f1_mean"
            ]
        )
        .all()

        and

        (
            performance_df[
                "macro_f1_mean"
            ]
            <=
            performance_df[
                "macro_f1_ci95_high"
            ]
        )
        .all()
    ):
        raise RuntimeError(
            "A performance mean lies "
            "outside its CI."
        )

    # -------------------------------------------------
    # Validate modality contrast summary.
    # -------------------------------------------------

    if (
        set(
            contrasts_df[
                "model"
            ]
        )
        !=
        set(
            MODEL_ORDER
        )
    ):
        raise RuntimeError(
            "Unexpected model set in "
            "contrast summary."
        )

    if (
        set(
            contrasts_df[
                "metric"
            ]
        )
        !=
        set(
            METRICS
        )
    ):
        raise RuntimeError(
            "Unexpected metric set in "
            "contrast summary."
        )

    if (
        set(
            contrasts_df[
                "contrast"
            ]
        )
        !=
        set(
            CONTRASTS
        )
    ):
        raise RuntimeError(
            "Unexpected contrast set."
        )

    contrast_combo_counts = (
        contrasts_df
        .groupby(
            [
                "model",
                "metric",
                "contrast",
            ]
        )
        .size()
    )

    if not (
        len(
            contrast_combo_counts
        )
        ==
        12
        and
        contrast_combo_counts
        .eq(
            1
        )
        .all()
    ):
        raise RuntimeError(
            "Contrast table does not "
            "contain exactly 12 unique "
            "planned tests."
        )

    if not (
        contrasts_df[
            "group_n"
        ]
        .eq(
            EXPECTED_GROUPS
        )
        .all()
    ):
        raise RuntimeError(
            "Contrast table group N "
            "is not consistently 43."
        )

    contrast_numeric_cols = [
        "mean_paired_difference",
        "ci95_low",
        "ci95_high",
        "wilcoxon_statistic",
        "wilcoxon_raw_p",
        "holm_adjusted_p",
    ]

    contrast_values = (
        contrasts_df[
            contrast_numeric_cols
        ]
        .to_numpy(
            dtype=float
        )
    )

    if not (
        np.isfinite(
            contrast_values
        )
        .all()
    ):
        raise RuntimeError(
            "Non-finite contrast summary "
            "value."
        )

    if not (
        contrasts_df[
            "wilcoxon_raw_p"
        ]
        .between(
            0.0,
            1.0,
        )
        .all()

        and

        contrasts_df[
            "holm_adjusted_p"
        ]
        .between(
            0.0,
            1.0,
        )
        .all()
    ):
        raise RuntimeError(
            "Invalid p-value in contrast "
            "summary."
        )

    if not (
        (
            contrasts_df[
                "holm_reject_alpha_0_05"
            ]
            ==
            (
                contrasts_df[
                    "holm_adjusted_p"
                ]
                <
                0.05
            )
        )
        .all()
    ):
        raise RuntimeError(
            "Holm rejection flags do "
            "not match alpha=0.05."
        )

    # -------------------------------------------------
    # Table A — pooled data.
    #
    # Do NOT call 43 a unique-person N because
    # cross-experiment identity equivalence is
    # unresolved.
    # -------------------------------------------------

    identity_status = (
        metrics_manifest.get(
            "cross_experiment_identity_status",
            "UNRESOLVED_FROM_AVAILABLE_RECORD",
        )
    )

    identity_limitation = (
        metrics_manifest.get(
            "cross_experiment_identity_limitation",
            (
                "Cross-experiment identity "
                "equivalence is unresolved."
            ),
        )
    )

    table_a = pd.DataFrame(
        [
            {
                "analysis_scope":
                    (
                        "secondary pooled robustness"
                    ),

                "qualified_group_count":
                    EXPECTED_GROUPS,

                "unique_person_N_claimed":
                    False,

                "pooled_rows":
                    EXPECTED_ROWS,

                "experiment_2_rows":
                    EXPECTED_EXP2_ROWS,

                "experiment_3_rows":
                    EXPECTED_EXP3_ROWS,

                "attend_rows":
                    EXPECTED_ATTEND,

                "distract_rows":
                    EXPECTED_DISTRACT,

                "eeg_feature_count":
                    12,

                "ecg_feature_count":
                    3,

                "fused_feature_count":
                    15,

                "grouping":
                    (
                        "experiment-qualified "
                        "participant IDs"
                    ),

                "cross_experiment_identity_status":
                    identity_status,

                "identity_limitation":
                    identity_limitation,

                "interpretation":
                    (
                        "robustness to combining "
                        "heterogeneous Exp2 and Exp3 "
                        "protocols; does not replace "
                        "separate primary analyses"
                    ),
            }
        ]
    )

    # -------------------------------------------------
    # Table B — pooled performance.
    # Preserve full numerical precision.
    # -------------------------------------------------

    table_b = (
        performance_df[
            [
                "model",
                "modality",
                "group_n",
                "balanced_accuracy_mean",
                "balanced_accuracy_ci95_low",
                "balanced_accuracy_ci95_high",
                "macro_f1_mean",
                "macro_f1_ci95_low",
                "macro_f1_ci95_high",
                "bootstrap_resamples",
                "bootstrap_seed",
                "analysis_level",
                "analysis_scope",
            ]
        ]
        .copy()
    )

    table_b[
        "secondary_analysis"
    ] = True

    # -------------------------------------------------
    # Table C — pooled modality contrasts.
    # -------------------------------------------------

    table_c = (
        contrasts_df[
            [
                "model",
                "metric",
                "contrast",
                "fused_modality",
                "comparator_modality",
                "group_n",
                "mean_paired_difference",
                "mean_paired_difference_percentage_points",
                "ci95_low",
                "ci95_high",
                "wilcoxon_statistic",
                "wilcoxon_raw_p",
                "holm_adjusted_p",
                "holm_reject_alpha_0_05",
                "zero_difference_count",
                "nonzero_difference_count",
                "bootstrap_resamples",
                "bootstrap_seed",
                "contrast_direction",
                "analysis_scope",
            ]
        ]
        .copy()
    )

    table_c[
        "secondary_analysis"
    ] = True

    # -------------------------------------------------
    # Save tables.
    # -------------------------------------------------

    table_a_path = (
        outdir
        /
        "phase6j_table_A_pooled_data.csv"
    )

    table_b_path = (
        outdir
        /
        "phase6j_table_B_pooled_performance.csv"
    )

    table_c_path = (
        outdir
        /
        "phase6j_table_C_pooled_modality_contrasts.csv"
    )

    table_a.to_csv(
        table_a_path,
        index=False,
    )

    table_b.to_csv(
        table_b_path,
        index=False,
    )

    table_c.to_csv(
        table_c_path,
        index=False,
    )

    # -------------------------------------------------
    # Figures 1 and 2.
    # -------------------------------------------------

    ba_png = (
        outdir
        /
        "phase6j_figure1_pooled_balanced_accuracy.png"
    )

    ba_pdf = (
        outdir
        /
        "phase6j_figure1_pooled_balanced_accuracy.pdf"
    )

    f1_png = (
        outdir
        /
        "phase6j_figure2_pooled_macro_f1.png"
    )

    f1_pdf = (
        outdir
        /
        "phase6j_figure2_pooled_macro_f1.pdf"
    )

    make_metric_figure(
        performance_df,
        "balanced_accuracy",
        ba_png,
        ba_pdf,
    )

    make_metric_figure(
        performance_df,
        "macro_f1",
        f1_png,
        f1_pdf,
    )

    # -------------------------------------------------
    # Final validation.
    # -------------------------------------------------

    table_outputs = [
        table_a_path,
        table_b_path,
        table_c_path,
    ]

    figure_outputs = [
        ba_png,
        ba_pdf,
        f1_png,
        f1_pdf,
    ]

    tables_exist = all(
        path.exists()
        and
        path.stat().st_size
        >
        0
        for path in table_outputs
    )

    figures_exist = all(
        path.exists()
        and
        path.stat().st_size
        >
        0
        for path in figure_outputs
    )

    no_model_ranking = bool(
        primary_freeze.get(
            "model_ranking_performed"
        )
        is False

        and

        metrics_manifest.get(
            "model_ranking_performed"
        )
        is False

        and

        inference_manifest.get(
            "model_ranking_performed"
        )
        is False
    )

    identity_unresolved = bool(
        identity_status
        ==
        "UNRESOLVED_FROM_AVAILABLE_RECORD"
    )

    checks = [
        (
            "Phase 6I primary-results "
            "freeze gate is PASS",
            primary_freeze.get(
                "gate"
            )
            ==
            "PASS",
        ),

        (
            "Primary results remain marked "
            "PRIMARY RESULTS FROZEN",
            primary_freeze.get(
                "freeze_status"
            )
            ==
            "PRIMARY RESULTS FROZEN",
        ),

        (
            "Primary freeze remains separate "
            "from pooled analysis",
            primary_freeze.get(
                "secondary_pooled_analysis_performed"
            )
            is False,
        ),

        (
            "Phase 6J-5 pooled metrics "
            "gate is PASS",
            metrics_manifest.get(
                "gate"
            )
            ==
            "PASS",
        ),

        (
            "Phase 6J-6 pooled inference "
            "gate is PASS",
            inference_manifest.get(
                "gate"
            )
            ==
            "PASS",
        ),

        (
            "Locked pooled SHA-256 matches",
            pooled_hash
            ==
            EXPECTED_POOLED_SHA256,
        ),

        (
            "Pooled data contains exactly "
            "464 rows and 43 qualified groups",
            (
                len(
                    pooled_df
                )
                ==
                EXPECTED_ROWS
                and
                pooled_df[
                    "pooled_group_id"
                ]
                .nunique()
                ==
                EXPECTED_GROUPS
            ),
        ),

        (
            "Pooled class balance is exactly "
            "232 Attend and 232 Distract",
            (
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
            ),
        ),

        (
            "Pooled source rows are exactly "
            "250 Exp2 and 214 Exp3",
            (
                experiment_counts.get(
                    2,
                    0,
                )
                ==
                EXPECTED_EXP2_ROWS
                and
                experiment_counts.get(
                    3,
                    0,
                )
                ==
                EXPECTED_EXP3_ROWS
            ),
        ),

        (
            "Performance reporting contains "
            "exactly 9 model-modality rows",
            len(
                table_b
            )
            ==
            9,
        ),

        (
            "Contrast reporting contains "
            "exactly 12 prespecified tests",
            len(
                table_c
            )
            ==
            12,
        ),

        (
            "Every reporting row uses "
            "43 experiment-qualified groups",
            bool(
                table_b[
                    "group_n"
                ]
                .eq(
                    EXPECTED_GROUPS
                )
                .all()

                and

                table_c[
                    "group_n"
                ]
                .eq(
                    EXPECTED_GROUPS
                )
                .all()
            ),
        ),

        (
            "Performance means and 95% CIs "
            "are finite and within [0,1]",
            bool(
                np.isfinite(
                    perf_values
                )
                .all()
                and
                (
                    perf_values
                    >=
                    0.0
                ).all()
                and
                (
                    perf_values
                    <=
                    1.0
                ).all()
            ),
        ),

        (
            "Every performance mean lies "
            "inside its reported 95% CI",
            bool(
                (
                    performance_df[
                        "balanced_accuracy_ci95_low"
                    ]
                    <=
                    performance_df[
                        "balanced_accuracy_mean"
                    ]
                ).all()

                and

                (
                    performance_df[
                        "balanced_accuracy_mean"
                    ]
                    <=
                    performance_df[
                        "balanced_accuracy_ci95_high"
                    ]
                ).all()

                and

                (
                    performance_df[
                        "macro_f1_ci95_low"
                    ]
                    <=
                    performance_df[
                        "macro_f1_mean"
                    ]
                ).all()

                and

                (
                    performance_df[
                        "macro_f1_mean"
                    ]
                    <=
                    performance_df[
                        "macro_f1_ci95_high"
                    ]
                ).all()
            ),
        ),

        (
            "Contrast p-values are finite "
            "and within [0,1]",
            bool(
                contrasts_df[
                    "wilcoxon_raw_p"
                ]
                .between(
                    0.0,
                    1.0,
                )
                .all()

                and

                contrasts_df[
                    "holm_adjusted_p"
                ]
                .between(
                    0.0,
                    1.0,
                )
                .all()
            ),
        ),

        (
            "Holm rejection flags match "
            "adjusted alpha 0.05",
            bool(
                (
                    contrasts_df[
                        "holm_reject_alpha_0_05"
                    ]
                    ==
                    (
                        contrasts_df[
                            "holm_adjusted_p"
                        ]
                        <
                        0.05
                    )
                )
                .all()
            ),
        ),

        (
            "Cross-experiment identity remains "
            "explicitly unresolved",
            identity_unresolved,
        ),

        (
            "All three pooled Tables A-C "
            "were generated",
            tables_exist,
        ),

        (
            "Both pooled point-and-CI figures "
            "were generated in PNG and PDF",
            figures_exist,
        ),

        (
            "No model-ranking output "
            "was generated",
            no_model_ranking,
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
    # Freeze output hashes.
    # -------------------------------------------------

    all_outputs = (
        table_outputs
        +
        figure_outputs
    )

    output_hashes = {
        path.name:
            sha256_file(
                path
            )
        for path
        in all_outputs
    }

    input_hashes = {
        "primary_freeze":
            sha256_file(
                primary_freeze_path
            ),

        "pooled_input":
            pooled_hash,

        "performance_summary":
            sha256_file(
                performance_path
            ),

        "metrics_manifest":
            sha256_file(
                metrics_manifest_path
            ),

        "modality_contrasts":
            sha256_file(
                contrast_path
            ),

        "inference_manifest":
            sha256_file(
                inference_manifest_path
            ),
    }

    finished_utc = utc_now_iso()

    elapsed_seconds = float(
        time.perf_counter()
        -
        start_time
    )

    freeze_manifest = {
        "phase":
            (
                "6J — Secondary Pooled "
                "Robustness Results Freeze"
            ),

        "gate":
            gate,

        "freeze_status":
            (
                "SECONDARY POOLED RESULTS FROZEN"
                if gate
                ==
                "PASS"
                else
                "NOT FROZEN"
            ),

        "secondary_analysis":
            True,

        "primary_results_remain_controlling":
            True,

        "primary_results_reported_separately":
            True,

        "pooled_grouping":
            (
                "43 experiment-qualified "
                "participant groups"
            ),

        "unique_person_N_claimed":
            False,

        "cross_experiment_identity_status":
            identity_status,

        "cross_experiment_identity_limitation":
            identity_limitation,

        "interpretation_scope":
            (
                "Secondary robustness to combining "
                "heterogeneous BBBD Experiment 2 "
                "and Experiment 3 protocols only. "
                "Does not replace the separate "
                "primary analyses."
            ),

        "construct_validity_boundary":
            (
                "Attend/Distract is an "
                "experimental-condition label. "
                "Fixed Attend-to-Distract order "
                "is inseparable from session order, "
                "repeated exposure/habituation, "
                "and the concurrent subtraction task."
            ),

        "dsrm_boundary":
            (
                "Offline archival-data classification "
                "evaluates component feasibility and "
                "modality contribution only; it does "
                "not validate a real-time closed-loop "
                "adaptive-learning system."
            ),

        "model_ranking_performed":
            False,

        "input_hashes":
            input_hashes,

        "table_outputs": [
            path.name
            for path
            in table_outputs
        ],

        "figure_outputs": [
            path.name
            for path
            in figure_outputs
        ],

        "output_hashes":
            output_hashes,

        "reporting_rules": {
            "table_A":
                (
                    "pooled rows, class balance, "
                    "experiment-qualified group count, "
                    "feature dimensions, and unresolved "
                    "cross-experiment identity note"
                ),

            "table_B":
                (
                    "participant-group mean balanced "
                    "accuracy and macro-F1 with 95% "
                    "participant-group bootstrap CIs "
                    "for every model × modality"
                ),

            "table_C":
                (
                    "EEG+ECG-minus-EEG and "
                    "EEG+ECG-minus-ECG paired effects, "
                    "paired 95% CIs, Wilcoxon statistic/"
                    "raw p, and Holm-adjusted p"
                ),

            "figures":
                (
                    "point-and-CI plots for pooled "
                    "balanced accuracy and macro-F1 "
                    "by modality and model"
                ),

            "interpretation_boundary":
                (
                    "Secondary pooled robustness only; "
                    "no pure-attention, cognitive-load, "
                    "real-time adaptation, learning-"
                    "outcome, or universal model-ranking "
                    "claim"
                ),
        },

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

            "matplotlib":
                matplotlib.__version__,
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

    freeze_manifest_path = (
        outdir
        /
        "phase6j_secondary_results_freeze.json"
    )

    with freeze_manifest_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            freeze_manifest,
            f,
            indent=2,
        )

    report_lines = [
        (
            "PHASE 6J — SECONDARY POOLED "
            "ROBUSTNESS RESULTS FREEZE"
        ),

        (
            "Tables A-C + pooled balanced-accuracy "
            "and macro-F1 point-and-CI figures"
        ),

        (
            "SECONDARY ANALYSIS ONLY — "
            "PRIMARY EXP2/EXP3 RESULTS REMAIN CONTROLLING"
        ),

        (
            "43 experiment-qualified groups; "
            "cross-experiment person identity "
            "remains unresolved"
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
                "FINAL PHASE 6J FREEZE GATE: "
                f"{gate}"
            ),

            (
                "SECONDARY RESULTS FREEZE STATUS: "
                + (
                    "SECONDARY POOLED RESULTS FROZEN"
                    if gate
                    ==
                    "PASS"
                    else
                    "NOT FROZEN"
                )
            ),

            (
                "Freeze manifest: "
                f"{freeze_manifest_path}"
            ),

            (
                "If PASS, Phase 6J is complete. "
                "Proceed next to Phase 6K "
                "poster-ready results packaging."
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
        "phase6j_freeze_validation_report.txt"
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