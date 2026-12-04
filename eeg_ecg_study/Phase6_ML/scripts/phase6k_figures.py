from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def bool_series(series: pd.Series):
    if series.dtype == bool:
        return series

    return (
        series
        .astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "true": True,
                "false": False,
                "1": True,
                "0": False,
            }
        )
    )


def create_primary_performance_figure(
    performance: pd.DataFrame,
    out_png: Path,
    out_pdf: Path,
):
    models = [
        "SVM",
        "Random Forest",
        "kNN",
    ]

    modalities = [
        "EEG",
        "ECG",
        "EEG+ECG",
    ]

    metric_specs = [
        (
            "Balanced Accuracy",
            "mean_balanced_accuracy",
            "balanced_accuracy_ci95_low",
            "balanced_accuracy_ci95_high",
        ),
        (
            "Macro-F1",
            "mean_macro_f1",
            "macro_f1_ci95_low",
            "macro_f1_ci95_high",
        ),
    ]

    experiments = [
        "Experiment 2",
        "Experiment 3",
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        sharey=True,
    )

    base_x = np.arange(
        len(models)
    )

    offsets = {
        "EEG": -0.18,
        "ECG": 0.0,
        "EEG+ECG": 0.18,
    }

    for row_index, experiment in enumerate(
        experiments
    ):
        for col_index, spec in enumerate(
            metric_specs
        ):
            metric_title, mean_col, low_col, high_col = spec

            ax = axes[
                row_index,
                col_index,
            ]

            subset = performance[
                performance[
                    "poster_experiment"
                ]
                ==
                experiment
            ]

            for modality in modalities:

                means = []
                lows = []
                highs = []

                for model in models:

                    row = subset[
                        (
                            subset["model"]
                            ==
                            model
                        )
                        &
                        (
                            subset["modality"]
                            ==
                            modality
                        )
                    ]

                    if len(row) != 1:
                        raise RuntimeError(
                            "Expected exactly one "
                            "performance row for "
                            f"{experiment}, {model}, "
                            f"{modality}."
                        )

                    r = row.iloc[0]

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

                means = np.array(
                    means
                )

                lows = np.array(
                    lows
                )

                highs = np.array(
                    highs
                )

                yerr = np.vstack(
                    [
                        means - lows,
                        highs - means,
                    ]
                )

                ax.errorbar(
                    base_x
                    +
                    offsets[
                        modality
                    ],
                    means,
                    yerr=yerr,
                    fmt="o",
                    capsize=4,
                    label=modality,
                )

            ax.set_title(
                f"{experiment}: "
                f"{metric_title}"
            )

            ax.set_xticks(
                base_x
            )

            ax.set_xticklabels(
                models
            )

            ax.set_ylim(
                0.0,
                1.0,
            )

            ax.set_ylabel(
                metric_title
            )

            ax.grid(
                axis="y",
                alpha=0.25,
            )

            if (
                row_index == 0
                and
                col_index == 1
            ):
                ax.legend(
                    title="Modality"
                )

    fig.suptitle(
        (
            "Primary Subject-Independent "
            "Performance by Experiment, "
            "Model, and Modality"
        ),
        fontsize=14,
    )

    fig.tight_layout(
        rect=[
            0,
            0,
            1,
            0.96,
        ]
    )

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


def create_contrast_figure(
    contrasts: pd.DataFrame,
    experiment: str,
    out_png: Path,
    out_pdf: Path,
):
    models = [
        "SVM",
        "Random Forest",
        "kNN",
    ]

    metrics = [
        "balanced_accuracy",
        "macro_f1",
    ]

    contrast_names = [
        "EEG+ECG_minus_EEG",
        "EEG+ECG_minus_ECG",
    ]

    subset = contrasts[
        contrasts[
            "poster_experiment"
        ]
        ==
        experiment
    ]

    rows = []

    for model in models:
        for metric in metrics:
            for contrast in contrast_names:

                row = subset[
                    (
                        subset["model"]
                        ==
                        model
                    )
                    &
                    (
                        subset["metric"]
                        ==
                        metric
                    )
                    &
                    (
                        subset["contrast"]
                        ==
                        contrast
                    )
                ]

                if len(row) != 1:
                    raise RuntimeError(
                        "Expected exactly one "
                        "contrast row for "
                        f"{experiment}, {model}, "
                        f"{metric}, {contrast}."
                    )

                r = row.iloc[0]

                comparator = (
                    "EEG"
                    if contrast
                    ==
                    "EEG+ECG_minus_EEG"
                    else
                    "ECG"
                )

                metric_label = (
                    "BA"
                    if metric
                    ==
                    "balanced_accuracy"
                    else
                    "Macro-F1"
                )

                rows.append(
                    {
                        "label":
                            (
                                f"{model} | "
                                f"{metric_label} | "
                                f"Fusion - {comparator}"
                            ),

                        "effect":
                            float(
                                r[
                                    "mean_paired_difference_percentage_points"
                                ]
                            ),

                        "low":
                            float(
                                r[
                                    "paired_ci95_low_percentage_points"
                                ]
                            ),

                        "high":
                            float(
                                r[
                                    "paired_ci95_high_percentage_points"
                                ]
                            ),
                    }
                )

    y = np.arange(
        len(rows)
    )

    effects = np.array(
        [
            row["effect"]
            for row in rows
        ]
    )

    lows = np.array(
        [
            row["low"]
            for row in rows
        ]
    )

    highs = np.array(
        [
            row["high"]
            for row in rows
        ]
    )

    labels = [
        row["label"]
        for row in rows
    ]

    xerr = np.vstack(
        [
            effects - lows,
            highs - effects,
        ]
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    ax.errorbar(
        effects,
        y,
        xerr=xerr,
        fmt="o",
        capsize=4,
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_yticks(
        y
    )

    ax.set_yticklabels(
        labels
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        (
            "Mean paired difference "
            "(percentage points; "
            "positive favors EEG+ECG)"
        )
    )

    ax.set_title(
        (
            f"{experiment}: "
            "EEG+ECG Minus Unimodal "
            "Performance"
        )
    )

    ax.grid(
        axis="x",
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
