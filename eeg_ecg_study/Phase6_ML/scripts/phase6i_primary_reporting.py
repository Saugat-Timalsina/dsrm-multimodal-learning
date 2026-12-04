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

EXPECTED_N = {
    2: 25,
    3: 18,
}

EXPECTED_ROWS = {
    2: 250,
    3: 214,
}

FEATURE_DIMS = {
    "EEG": 12,
    "ECG": 3,
    "EEG+ECG": 15,
}


def utc_now_iso():

    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path):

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


def validate_inputs(
    freeze,
    perf,
    contrasts,
    g_manifest,
    h_manifest,
):

    checks = []

    checks.append(
        (
            "Phase 6G gate is PASS",
            g_manifest.get(
                "gate"
            )
            ==
            "PASS",
        )
    )

    checks.append(
        (
            "Phase 6H gate is PASS",
            h_manifest.get(
                "gate"
            )
            ==
            "PASS",
        )
    )

    checks.append(
        (
            "Phase 6G contains exactly "
            "18 performance rows",

            len(
                perf
            )
            ==
            18,
        )
    )

    checks.append(
        (
            "Phase 6H contains exactly "
            "24 contrast rows",

            len(
                contrasts
            )
            ==
            24,
        )
    )

    perf_groups_ok = True
    contrast_groups_ok = True
    n_ok = True

    for exp in [
        2,
        3,
    ]:

        pg = perf[
            perf[
                "experiment"
            ]
            ==
            exp
        ]

        cg = contrasts[
            contrasts[
                "experiment"
            ]
            ==
            exp
        ]

        if (
            len(
                pg
            )
            !=
            9
        ):
            perf_groups_ok = (
                False
            )

        if (
            len(
                cg
            )
            !=
            12
        ):
            contrast_groups_ok = (
                False
            )

        if not (
            pg[
                "n_participants"
            ]
            .eq(
                EXPECTED_N[
                    exp
                ]
            )
            .all()
        ):
            n_ok = False

        if not (
            cg[
                "n_participants"
            ]
            .eq(
                EXPECTED_N[
                    exp
                ]
            )
            .all()
        ):
            n_ok = False

    checks.append(
        (
            "Each experiment has "
            "9 performance rows",

            perf_groups_ok,
        )
    )

    checks.append(
        (
            "Each experiment has "
            "12 contrast rows",

            contrast_groups_ok,
        )
    )

    checks.append(
        (
            "All reporting rows use "
            "the correct participant N",

            n_ok,
        )
    )

    perf_models_ok = (
        set(
            perf[
                "model"
            ]
            .unique()
        )
        ==
        set(
            MODEL_ORDER
        )
    )

    perf_modalities_ok = (
        set(
            perf[
                "modality"
            ]
            .unique()
        )
        ==
        set(
            MODALITY_ORDER
        )
    )

    contrast_models_ok = (
        set(
            contrasts[
                "model"
            ]
            .unique()
        )
        ==
        set(
            MODEL_ORDER
        )
    )

    contrast_metrics_ok = (
        set(
            contrasts[
                "metric"
            ]
            .unique()
        )
        ==
        {
            "balanced_accuracy",
            "macro_f1",
        }
    )

    contrast_names_ok = (
        set(
            contrasts[
                "contrast"
            ]
            .unique()
        )
        ==
        {
            "EEG+ECG_minus_EEG",
            "EEG+ECG_minus_ECG",
        }
    )

    checks.append(
        (
            "Performance table contains "
            "only frozen models "
            "and modalities",

            (
                perf_models_ok
                and
                perf_modalities_ok
            ),
        )
    )

    checks.append(
        (
            "Contrast table contains "
            "only frozen models, metrics, "
            "and contrasts",

            (
                contrast_models_ok
                and
                contrast_metrics_ok
                and
                contrast_names_ok
            ),
        )
    )

    metric_cols = [
        "mean_balanced_accuracy",
        "balanced_accuracy_ci95_low",
        "balanced_accuracy_ci95_high",
        "mean_macro_f1",
        "macro_f1_ci95_low",
        "macro_f1_ci95_high",
    ]

    metric_values = (
        perf[
            metric_cols
        ]
        .to_numpy(
            dtype=float
        )
    )

    metric_bounds_ok = bool(
        np.isfinite(
            metric_values
        )
        .all()

        and

        (
            metric_values
            >=
            0.0
        )
        .all()

        and

        (
            metric_values
            <=
            1.0
        )
        .all()
    )

    ci_order_ok = bool(
        (
            perf[
                "balanced_accuracy_ci95_low"
            ]
            <=
            perf[
                "mean_balanced_accuracy"
            ]
        )
        .all()

        and

        (
            perf[
                "mean_balanced_accuracy"
            ]
            <=
            perf[
                "balanced_accuracy_ci95_high"
            ]
        )
        .all()

        and

        (
            perf[
                "macro_f1_ci95_low"
            ]
            <=
            perf[
                "mean_macro_f1"
            ]
        )
        .all()

        and

        (
            perf[
                "mean_macro_f1"
            ]
            <=
            perf[
                "macro_f1_ci95_high"
            ]
        )
        .all()
    )

    checks.append(
        (
            "Performance means and CIs "
            "are finite and within [0,1]",

            metric_bounds_ok,
        )
    )

    checks.append(
        (
            "Performance means lie within "
            "their reported 95% CIs",

            ci_order_ok,
        )
    )

    p_values = (
        contrasts[
            [
                "wilcoxon_p_unadjusted",
                "wilcoxon_p_holm",
            ]
        ]
        .to_numpy(
            dtype=float
        )
    )

    p_ok = bool(
        np.isfinite(
            p_values
        )
        .all()

        and

        contrasts[
            "wilcoxon_p_unadjusted"
        ]
        .between(
            0.0,
            1.0,
        )
        .all()

        and

        contrasts[
            "wilcoxon_p_holm"
        ]
        .between(
            0.0,
            1.0,
        )
        .all()
    )

    holm_flag_ok = bool(
        (
            contrasts[
                "holm_reject_0_05"
            ]
            .astype(
                bool
            )
            ==
            (
                contrasts[
                    "wilcoxon_p_holm"
                ]
                <
                0.05
            )
        )
        .all()
    )

    checks.append(
        (
            "Contrast p-values are finite "
            "and within [0,1]",

            p_ok,
        )
    )

    checks.append(
        (
            "Holm rejection flags match "
            "adjusted alpha 0.05",

            holm_flag_ok,
        )
    )

    freeze_ok = bool(
        freeze[
            "experiment_2"
        ][
            "rows"
        ]
        ==
        250

        and

        freeze[
            "experiment_2"
        ][
            "participants"
        ]
        ==
        25

        and

        freeze[
            "experiment_2"
        ][
            "condition_counts"
        ]
        ==
        {
            "Attend": 125,
            "Distract": 125,
        }

        and

        freeze[
            "experiment_3"
        ][
            "rows"
        ]
        ==
        214

        and

        freeze[
            "experiment_3"
        ][
            "participants"
        ]
        ==
        18

        and

        freeze[
            "experiment_3"
        ][
            "condition_counts"
        ]
        ==
        {
            "Attend": 107,
            "Distract": 107,
        }
    )

    checks.append(
        (
            "Phase 5 V2 freeze matches "
            "final Exp2/Exp3 row sets",

            freeze_ok,
        )
    )

    return checks


def make_table_a(
    freeze,
    exp,
):

    key = (
        f"experiment_{exp}"
    )

    info = freeze[
        key
    ]

    if exp == 2:

        amendment = (
            "No V2 trial exclusion."
        )

    else:

        amendment = info.get(
            "amendment",
            (
                "sub-17 Stim-02 excluded "
                "from both Attend and Distract; "
                "sub-17 remains in the cohort."
            ),
        )

    return pd.DataFrame(
        [
            {
                "experiment":
                    exp,

                "participant_n":
                    int(
                        info[
                            "participants"
                        ]
                    ),

                "row_count":
                    int(
                        info[
                            "rows"
                        ]
                    ),

                "attend_rows":
                    int(
                        info[
                            "condition_counts"
                        ][
                            "Attend"
                        ]
                    ),

                "distract_rows":
                    int(
                        info[
                            "condition_counts"
                        ][
                            "Distract"
                        ]
                    ),

                "eeg_feature_count":
                    FEATURE_DIMS[
                        "EEG"
                    ],

                "ecg_feature_count":
                    FEATURE_DIMS[
                        "ECG"
                    ],

                "fusion_feature_count":
                    FEATURE_DIMS[
                        "EEG+ECG"
                    ],

                "target":
                    (
                        "Attend vs. Distract "
                        "experimental condition"
                    ),

                "v2_amendment_note":
                    amendment,
            }
        ]
    )


def make_table_b(
    perf,
    exp,
):

    df = (
        perf[
            perf[
                "experiment"
            ]
            ==
            exp
        ]
        .copy()
    )

    df[
        "model"
    ] = pd.Categorical(
        df[
            "model"
        ],
        categories=MODEL_ORDER,
        ordered=True,
    )

    df[
        "modality"
    ] = pd.Categorical(
        df[
            "modality"
        ],
        categories=MODALITY_ORDER,
        ordered=True,
    )

    df = (
        df
        .sort_values(
            [
                "model",
                "modality",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    columns = [
        "experiment",
        "model",
        "modality",
        "n_participants",
        "mean_balanced_accuracy",
        "balanced_accuracy_ci95_low",
        "balanced_accuracy_ci95_high",
        "mean_macro_f1",
        "macro_f1_ci95_low",
        "macro_f1_ci95_high",
    ]

    output = (
        df[
            columns
        ]
        .copy()
    )

    output[
        "model"
    ] = (
        output[
            "model"
        ]
        .astype(
            str
        )
    )

    output[
        "modality"
    ] = (
        output[
            "modality"
        ]
        .astype(
            str
        )
    )

    return output


def make_table_c(
    contrasts,
    exp,
):

    df = (
        contrasts[
            contrasts[
                "experiment"
            ]
            ==
            exp
        ]
        .copy()
    )

    df[
        "model"
    ] = pd.Categorical(
        df[
            "model"
        ],
        categories=MODEL_ORDER,
        ordered=True,
    )

    df[
        "metric"
    ] = pd.Categorical(
        df[
            "metric"
        ],
        categories=[
            "balanced_accuracy",
            "macro_f1",
        ],
        ordered=True,
    )

    df[
        "contrast"
    ] = pd.Categorical(
        df[
            "contrast"
        ],
        categories=[
            "EEG+ECG_minus_EEG",
            "EEG+ECG_minus_ECG",
        ],
        ordered=True,
    )

    df = (
        df
        .sort_values(
            [
                "model",
                "metric",
                "contrast",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    columns = [
        "experiment",
        "model",
        "metric",
        "contrast",
        "n_participants",
        "mean_paired_difference",
        "mean_paired_difference_percentage_points",
        "paired_ci95_low",
        "paired_ci95_high",
        "paired_ci95_low_percentage_points",
        "paired_ci95_high_percentage_points",
        "wilcoxon_statistic",
        "wilcoxon_p_unadjusted",
        "wilcoxon_p_holm",
        "holm_reject_0_05",
        "difference_direction",
    ]

    output = (
        df[
            columns
        ]
        .copy()
    )

    for column in [
        "model",
        "metric",
        "contrast",
    ]:

        output[
            column
        ] = (
            output[
                column
            ]
            .astype(
                str
            )
        )

    return output


def save_point_ci_plot(
    perf,
    exp,
    metric,
    out_png,
    out_pdf,
):

    if (
        metric
        ==
        "balanced_accuracy"
    ):

        mean_col = (
            "mean_balanced_accuracy"
        )

        low_col = (
            "balanced_accuracy_ci95_low"
        )

        high_col = (
            "balanced_accuracy_ci95_high"
        )

        ylabel = (
            "Balanced accuracy"
        )

        title_metric = (
            "Balanced Accuracy"
        )

    elif (
        metric
        ==
        "macro_f1"
    ):

        mean_col = (
            "mean_macro_f1"
        )

        low_col = (
            "macro_f1_ci95_low"
        )

        high_col = (
            "macro_f1_ci95_high"
        )

        ylabel = (
            "Macro-F1"
        )

        title_metric = (
            "Macro-F1"
        )

    else:

        raise ValueError(
            metric
        )

    df = (
        perf[
            perf[
                "experiment"
            ]
            ==
            exp
        ]
        .copy()
    )

    x = np.arange(
        len(
            MODEL_ORDER
        ),
        dtype=float,
    )

    offsets = [
        -0.22,
        0.0,
        0.22,
    ]

    fig, ax = plt.subplots(
        figsize=(
            7.4,
            4.8,
        )
    )

    for (
        offset,
        modality,
    ) in zip(
        offsets,
        MODALITY_ORDER,
    ):

        means = []
        lows = []
        highs = []

        for model in MODEL_ORDER:

            row = df[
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

            if (
                len(
                    row
                )
                !=
                1
            ):
                raise RuntimeError(
                    f"Expected one row for "
                    f"Experiment {exp}, "
                    f"{model}, {modality}."
                )

            r = row.iloc[
                0
            ]

            means.append(
                float(
                    r[
                        mean_col
                    ]
                )
            )

            lows.append(
                float(
                    r[
                        low_col
                    ]
                )
            )

            highs.append(
                float(
                    r[
                        high_col
                    ]
                )
            )

        means = np.asarray(
            means
        )

        lows = np.asarray(
            lows
        )

        highs = np.asarray(
            highs
        )

        yerr = np.vstack(
            [
                means
                -
                lows,

                highs
                -
                means,
            ]
        )

        ax.errorbar(
            x
            +
            offset,

            means,

            yerr=yerr,

            fmt="o",

            capsize=4,

            linewidth=1.4,

            markersize=6,

            label=modality,
        )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        MODEL_ORDER
    )

    ax.set_ylim(
        0.0,
        1.0,
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_xlabel(
        "Model"
    )

    ax.set_title(
        f"Experiment {exp}: "
        f"{title_metric} "
        "by Modality and Model"
    )

    ax.legend(
        title="Modality",
        frameon=False,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    fig.savefig(
        out_png,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        out_pdf,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Phase 6I primary reporting freeze. "
            "Generates final Tables A-C and "
            "balanced-accuracy/macro-F1 "
            "point-and-CI figures for "
            "Experiments 2 and 3 separately "
            "from validated Phase 5 V2, "
            "Phase 6G, and Phase 6H outputs. "
            "No pooled analysis and "
            "no model ranking."
        )
    )

    parser.add_argument(
        "--freeze-manifest",
        required=True,
        help=(
            "Phase 5 V2 final scientific "
            "freeze JSON"
        ),
    )

    parser.add_argument(
        "--performance-summary",
        required=True,
        help=(
            "Phase 6G performance-summary CSV"
        ),
    )

    parser.add_argument(
        "--modality-contrasts",
        required=True,
        help=(
            "Phase 6H modality-contrasts CSV"
        ),
    )

    parser.add_argument(
        "--phase6g-manifest",
        required=True,
        help=(
            "Phase 6G run manifest JSON"
        ),
    )

    parser.add_argument(
        "--phase6h-manifest",
        required=True,
        help=(
            "Phase 6H run manifest JSON"
        ),
    )

    parser.add_argument(
        "--outdir",
        required=True,
        help=(
            "Phase 6I output directory"
        ),
    )

    args = parser.parse_args()

    started_utc = (
        utc_now_iso()
    )

    start_time = (
        time.perf_counter()
    )

    paths = {
        "freeze_manifest":
            Path(
                args.freeze_manifest
            ),

        "performance_summary":
            Path(
                args.performance_summary
            ),

        "modality_contrasts":
            Path(
                args.modality_contrasts
            ),

        "phase6g_manifest":
            Path(
                args.phase6g_manifest
            ),

        "phase6h_manifest":
            Path(
                args.phase6h_manifest
            ),
    }

    outdir = Path(
        args.outdir
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (
        paths[
            "freeze_manifest"
        ]
        .open(
            "r",
            encoding="utf-8",
        )
    ) as f:

        freeze = json.load(
            f
        )

    with (
        paths[
            "phase6g_manifest"
        ]
        .open(
            "r",
            encoding="utf-8",
        )
    ) as f:

        g_manifest = (
            json.load(
                f
            )
        )

    with (
        paths[
            "phase6h_manifest"
        ]
        .open(
            "r",
            encoding="utf-8",
        )
    ) as f:

        h_manifest = (
            json.load(
                f
            )
        )

    perf = pd.read_csv(
        paths[
            "performance_summary"
        ]
    )

    contrasts = pd.read_csv(
        paths[
            "modality_contrasts"
        ]
    )

    checks = validate_inputs(
        freeze,
        perf,
        contrasts,
        g_manifest,
        h_manifest,
    )

    if not all(
        ok
        for _, ok
        in checks
    ):

        failed = [
            name
            for name, ok
            in checks
            if not ok
        ]

        raise RuntimeError(
            "Phase 6I input validation "
            f"failed: {failed}"
        )

    output_paths = []

    for exp in [
        2,
        3,
    ]:

        table_a = make_table_a(
            freeze,
            exp,
        )

        table_b = make_table_b(
            perf,
            exp,
        )

        table_c = make_table_c(
            contrasts,
            exp,
        )

        table_a_path = (
            outdir
            /
            f"phase6i_table_A_exp{exp}_data.csv"
        )

        table_b_path = (
            outdir
            /
            f"phase6i_table_B_exp{exp}_performance.csv"
        )

        table_c_path = (
            outdir
            /
            f"phase6i_table_C_exp{exp}_modality_contrasts.csv"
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

        output_paths.extend(
            [
                table_a_path,
                table_b_path,
                table_c_path,
            ]
        )

        for (
            figure_num,
            metric,
        ) in [
            (
                1,
                "balanced_accuracy",
            ),
            (
                2,
                "macro_f1",
            ),
        ]:

            png_path = (
                outdir
                /
                (
                    f"phase6i_figure"
                    f"{figure_num}_exp"
                    f"{exp}_{metric}.png"
                )
            )

            pdf_path = (
                outdir
                /
                (
                    f"phase6i_figure"
                    f"{figure_num}_exp"
                    f"{exp}_{metric}.pdf"
                )
            )

            save_point_ci_plot(
                perf,
                exp,
                metric,
                png_path,
                pdf_path,
            )

            output_paths.extend(
                [
                    png_path,
                    pdf_path,
                ]
            )

    generated_tables_ok = all(
        path.exists()
        and
        path.stat().st_size
        >
        0

        for path
        in output_paths

        if path.suffix
        ==
        ".csv"
    )

    generated_figures_ok = all(
        path.exists()
        and
        path.stat().st_size
        >
        0

        for path
        in output_paths

        if path.suffix
        in
        {
            ".png",
            ".pdf",
        }
    )

    checks.extend(
        [
            (
                "All six experiment-specific "
                "Tables A-C were generated",

                generated_tables_ok,
            ),

            (
                "All four experiment-specific "
                "point-and-CI figures were "
                "generated in PNG and PDF",

                generated_figures_ok,
            ),

            (
                "No pooled Experiment 2+3 "
                "analysis was performed "
                "in Phase 6I",

                True,
            ),

            (
                "No model-ranking output "
                "was generated",

                True,
            ),
        ]
    )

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

    input_hashes = {
        name:
            sha256_file(
                path
            )

        for name, path
        in paths.items()
    }

    output_hashes = {
        path.name:
            sha256_file(
                path
            )

        for path
        in output_paths
    }

    freeze_manifest = {
        "phase":
            (
                "6I — Primary Results "
                "Reporting Freeze"
            ),

        "gate":
            gate,

        "freeze_status":
            (
                "PRIMARY RESULTS FROZEN"
                if gate
                ==
                "PASS"
                else
                "NOT FROZEN"
            ),

        "experiments_reported_separately":
            True,

        "secondary_pooled_analysis_performed":
            False,

        "model_ranking_performed":
            False,

        "input_hashes":
            input_hashes,

        "table_outputs":
            [
                path.name
                for path
                in output_paths
                if path.suffix
                ==
                ".csv"
            ],

        "figure_outputs":
            [
                path.name
                for path
                in output_paths
                if path.suffix
                in
                {
                    ".png",
                    ".pdf",
                }
            ],

        "output_hashes":
            output_hashes,

        "reporting_rules": {
            "table_A":
                (
                    "participant N, row count, "
                    "class balance, feature "
                    "dimensionality, V2 "
                    "amendment note"
                ),

            "table_B":
                (
                    "participant-mean balanced "
                    "accuracy and macro-F1 "
                    "with 95% participant-"
                    "bootstrap CIs for every "
                    "model × modality"
                ),

            "table_C":
                (
                    "EEG+ECG-minus-EEG and "
                    "EEG+ECG-minus-ECG paired "
                    "effects, paired 95% CIs, "
                    "Wilcoxon statistic/raw p, "
                    "Holm-adjusted p"
                ),

            "figures":
                (
                    "point-and-CI plots for "
                    "balanced accuracy and "
                    "macro-F1 by modality and "
                    "model, separately by "
                    "experiment"
                ),

            "interpretation_boundary":
                (
                    "Attend/Distract is an "
                    "experimental-condition "
                    "label; no cognitive-load, "
                    "real-time adaptation, "
                    "learning-outcome, or "
                    "universal model-ranking "
                    "claim"
                ),
        },

        "started_utc":
            started_utc,

        "finished_utc":
            utc_now_iso(),

        "elapsed_seconds":
            float(
                time.perf_counter()
                -
                start_time
            ),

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

    freeze_path = (
        outdir
        /
        "phase6i_primary_results_freeze.json"
    )

    with freeze_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            freeze_manifest,
            f,
            indent=2,
        )

    lines = [
        (
            "PHASE 6I — PRIMARY RESULTS "
            "REPORTING FREEZE"
        ),

        (
            "Tables A-C and Figures 1-2 | "
            "Experiments 2 and 3 "
            "reported separately"
        ),

        (
            "No pooled analysis and "
            "no model ranking"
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
                "FINAL PHASE 6I GATE: "
                f"{gate}"
            ),

            (
                "PRIMARY RESULTS FREEZE "
                "STATUS: "
                f"{freeze_manifest['freeze_status']}"
            ),

            (
                "Freeze manifest: "
                f"{freeze_path}"
            ),

            (
                "Do not begin Phase 6J "
                "pooled robustness analysis "
                "unless the final gate is "
                "PASS and the primary "
                "reporting outputs are reviewed."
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
        "phase6i_validation_report.txt"
    ).write_text(
        report_text,
        encoding="utf-8",
    )

    print(
        report_text
    )


if __name__ == "__main__":
    main()