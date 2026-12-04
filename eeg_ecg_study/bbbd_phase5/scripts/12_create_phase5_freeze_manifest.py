"""
Phase 5 — Final Feature-Table Freeze Manifest

Purpose:
Create one machine-readable audit boundary before modeling begins.

This script:
- verifies both frozen feature tables,
- recomputes SHA-256 hashes,
- records row/participant/class counts,
- records predictor definitions,
- records frozen configuration hashes,
- records software versions,
- records key Phase 5 implementation decisions.

It does NOT:
- normalize predictors,
- compare conditions,
- train models,
- tune hyperparameters,
- compute balanced accuracy or macro-F1.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import scipy


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)


EXPECTED = {
    "2": {
        "rows": 250,
        "participants": 25,
        "attend": 125,
        "distract": 125,
        "sha256": (
            "cad14306217f7b7b4ed7df16bc941d9"
            "edcbabaf54ffef79b990a40054029ab0d"
        ),
    },
    "3": {
        "rows": 216,
        "participants": 18,
        "attend": 108,
        "distract": 108,
        "sha256": (
            "cd561699540c5fc77079c3f4b33f2d"
            "eec9088f2817217adc2ceb5abacf8b0cfe"
        ),
    },
}


PREDICTOR_COLUMNS = [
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
    "mean_hr",
    "rmssd",
    "sdnn",
]


CONFIG_FILES = [
    "config/feature_config.json",
    "config/eeg_feature_extraction.json",
    "config/rr_qc_rule.json",
    "config/eeg_channel_region_mapping.json",
]


IMPLEMENTATION_FILES = [
    "src/bbbd_phase5/feature_pipeline.py",
    "scripts/10_extract_exp2_features.py",
    "scripts/11_extract_exp3_features.py",
]


def sha256_file(
    path: Path,
) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            chunk = file.read(
                1024 * 1024
            )

            if not chunk:
                break

            digest.update(
                chunk
            )

    return digest.hexdigest()


def inspect_feature_table(
    experiment: str,
) -> dict:

    feature_path = (
        PROJECT_ROOT
        / "outputs"
        / "features"
        / f"exp{experiment}_features.csv"
    )

    if not feature_path.exists():
        raise RuntimeError(
            f"Feature table missing: "
            f"{feature_path}"
        )

    df = pd.read_csv(
        feature_path
    )

    expected = EXPECTED[
        experiment
    ]

    actual_hash = sha256_file(
        feature_path
    )

    if actual_hash != expected[
        "sha256"
    ]:
        raise RuntimeError(
            f"Experiment {experiment} "
            "feature-table SHA-256 changed."
        )

    if len(df) != expected[
        "rows"
    ]:
        raise RuntimeError(
            f"Experiment {experiment} "
            "row count mismatch."
        )

    participant_count = int(
        df[
            "participant_id"
        ].nunique()
    )

    if participant_count != expected[
        "participants"
    ]:
        raise RuntimeError(
            f"Experiment {experiment} "
            "participant count mismatch."
        )

    condition_counts = (
        df[
            "condition"
        ]
        .value_counts()
        .to_dict()
    )

    if condition_counts.get(
        "Attend",
        0,
    ) != expected["attend"]:

        raise RuntimeError(
            f"Experiment {experiment} "
            "Attend count mismatch."
        )

    if condition_counts.get(
        "Distract",
        0,
    ) != expected[
        "distract"
    ]:

        raise RuntimeError(
            f"Experiment {experiment} "
            "Distract count mismatch."
        )

    missing_predictors = [
        column
        for column
        in PREDICTOR_COLUMNS
        if column not in df.columns
    ]

    if missing_predictors:
        raise RuntimeError(
            f"Experiment {experiment} "
            f"missing predictors: "
            f"{missing_predictors}"
        )

    predictor_matrix = (
        df[
            PREDICTOR_COLUMNS
        ]
        .to_numpy(
            dtype=float
        )
    )

    if not np.isfinite(
        predictor_matrix
    ).all():

        raise RuntimeError(
            f"Experiment {experiment} "
            "contains non-finite predictors."
        )

    duplicate_keys = int(
        df.duplicated(
            subset=[
                "participant_id",
                "experiment",
                "session",
                "trial",
            ]
        ).sum()
    )

    if duplicate_keys != 0:
        raise RuntimeError(
            f"Experiment {experiment} "
            "contains duplicate trial keys."
        )

    qc_counts = (
        df[
            "feature_qc_status"
        ]
        .value_counts()
        .to_dict()
    )

    if qc_counts.get(
        "PASS",
        0,
    ) != expected[
        "rows"
    ]:

        raise RuntimeError(
            f"Experiment {experiment} "
            "contains non-PASS feature rows."
        )

    window_lengths = (
        df[
            "window_end_s"
        ]
        -
        df[
            "window_start_s"
        ]
    )

    if not np.allclose(
        window_lengths.to_numpy(
            dtype=float
        ),
        120.0,
        rtol=0.0,
        atol=1e-8,
    ):

        raise RuntimeError(
            f"Experiment {experiment} "
            "window lengths are not 120 s."
        )

    return {
        "path": str(
            feature_path
        ),
        "sha256": (
            actual_hash
        ),
        "rows": int(
            len(df)
        ),
        "participants": (
            participant_count
        ),
        "condition_counts": {
            key: int(value)
            for key, value
            in condition_counts.items()
        },
        "predictor_count": (
            len(
                PREDICTOR_COLUMNS
            )
        ),
        "predictors": (
            PREDICTOR_COLUMNS
        ),
        "all_predictors_finite": True,
        "duplicate_trial_keys": (
            duplicate_keys
        ),
        "feature_qc_counts": {
            key: int(value)
            for key, value
            in qc_counts.items()
        },
        "window_length_s": 120.0,
        "status": (
            "VERIFIED AND FROZEN"
        ),
    }


def hash_project_files(
    relative_paths: list[str],
) -> dict:

    results = {}

    for relative_path in relative_paths:

        path = (
            PROJECT_ROOT
            / relative_path
        )

        if not path.exists():

            raise RuntimeError(
                f"Freeze dependency missing: "
                f"{path}"
            )

        results[
            relative_path
        ] = {
            "sha256": (
                sha256_file(
                    path
                )
            ),
            "size_bytes": int(
                path.stat().st_size
            ),
        }

    return results


def main() -> None:

    print("=" * 78)
    print(
        "PHASE 5 — FINAL FEATURE-TABLE "
        "FREEZE MANIFEST"
    )
    print("=" * 78)

    print()

    exp2 = inspect_feature_table(
        "2"
    )

    print(
        "Experiment 2: VERIFIED"
    )

    exp3 = inspect_feature_table(
        "3"
    )

    print(
        "Experiment 3: VERIFIED"
    )

    config_hashes = (
        hash_project_files(
            CONFIG_FILES
        )
    )

    implementation_hashes = (
        hash_project_files(
            IMPLEMENTATION_FILES
        )
    )

    manifest = {
        "phase": (
            "Phase 5 — Local Data "
            "Pipeline Implementation"
        ),

        "artifact": (
            "Final feature-table "
            "freeze manifest"
        ),

        "status": (
            "VERIFIED AND FROZEN — "
            "READY FOR MODELING PROTOCOL "
            "IMPLEMENTATION"
        ),

        "primary_analysis_structure": {
            "experiment_2": (
                "separate primary analysis"
            ),
            "experiment_3": (
                "separate primary analysis"
            ),
            "pooled_analysis": (
                "secondary robustness "
                "analysis only"
            ),
        },

        "target": (
            "Attentive vs. Distracted "
            "experimental condition"
        ),

        "construct_validity_note": (
            "The fixed Attentive-to-"
            "Distracted order confounds "
            "condition with repeated exposure, "
            "session order, habituation, and "
            "the concurrent subtraction task."
        ),

        "feature_tables": {
            "experiment_2": exp2,
            "experiment_3": exp3,
        },

        "feature_design": {
            "analysis_window_s": 120.0,
            "windows_per_trial": 1,
            "overlap_between_ml_windows": False,

            "eeg": {
                "predictor_count": 12,
                "bands_hz": {
                    "theta": "[4, 8)",
                    "alpha": "[8, 13)",
                    "beta": "[13, 30]",
                },
                "regions": [
                    "frontal",
                    "central",
                    "parietal",
                    "occipital",
                ],
                "representation": (
                    "regional mean of "
                    "channel-level log10 "
                    "absolute Welch band power"
                ),
            },

            "ecg": {
                "predictor_count": 3,
                "features": [
                    "mean_hr",
                    "rmssd",
                    "sdnn",
                ],
                "units": {
                    "mean_hr": (
                        "beats_per_minute"
                    ),
                    "rmssd": (
                        "milliseconds"
                    ),
                    "sdnn": (
                        "milliseconds"
                    ),
                },
            },

            "fusion": {
                "type": (
                    "early feature-level "
                    "concatenation"
                ),
                "predictor_count": 15,
            },
        },

        "eeg_source_decision": {
            "source_type": (
                "uniform non-derivative "
                "released EEG BDF"
            ),
            "verified_trial_count": 466,
            "reason": (
                "All 466 frozen trials have "
                "readable uniform non-derivative "
                "EEG BDFs. One Experiment 3 "
                "derivative EEG product is absent; "
                "mixing derivative and "
                "non-derivative sources was "
                "therefore avoided."
            ),
        },

        "rr_qc": {
            "status": (
                "VERIFIED AND FROZEN"
            ),
            "minimum_rr_s": 0.30,
            "maximum_rr_s": 2.00,
            "minimum_valid_rr_count": 30,
            "minimum_valid_rr_proportion": 0.80,
            "rmssd_rule": (
                "Only originally adjacent "
                "RR intervals are differenced "
                "when both intervals are valid."
            ),
            "all_windows_passed": True,
            "experiment_3_invalid_rr_intervals": 1,
        },

        "normalization": {
            "applied_to_frozen_tables": False,
            "future_rule": (
                "Fit z-standardization "
                "only on training participants "
                "inside each LOSO fold."
            ),
        },

        "modeling_status": {
            "models_trained": False,
            "hyperparameters_tuned": False,
            "modality_performance_compared": False,
            "balanced_accuracy_computed": False,
            "macro_f1_computed": False,
        },

        "environment": {
            "python": (
                sys.version
            ),
            "platform": (
                platform.platform()
            ),
            "numpy": (
                np.__version__
            ),
            "pandas": (
                pd.__version__
            ),
            "scipy": (
                scipy.__version__
            ),
            "mne": (
                mne.__version__
            ),
        },

        "frozen_config_files": (
            config_hashes
        ),

        "frozen_implementation_files": (
            implementation_hashes
        ),

        "change_control": {
            "rule": (
                "After this manifest is "
                "created, feature definitions, "
                "source selection, windowing, "
                "RR thresholds, channel mapping, "
                "PSD settings, and frozen feature "
                "tables must not be changed based "
                "on model results."
            ),
            "exception": (
                "A documented implementation "
                "or data error may trigger a "
                "versioned correction, requiring "
                "regeneration and a new manifest."
            ),
        },

        "interpretation_scope": (
            "The offline archival-data study "
            "evaluates learner-state estimation "
            "components and modality contribution "
            "for the DSRM framework. It does not "
            "validate a real-time closed-loop "
            "adaptive-learning system."
        ),
    }

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "logs"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / "phase5_feature_table_freeze.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )

    manifest_hash = (
        sha256_file(
            output_path
        )
    )

    print()

    print(
        "Experiment 2 rows:",
        exp2["rows"],
    )

    print(
        "Experiment 3 rows:",
        exp3["rows"],
    )

    print(
        "Total frozen feature rows:",
        (
            exp2["rows"]
            + exp3["rows"]
        ),
    )

    print()

    print(
        "Experiment 2 SHA-256:"
    )

    print(
        " ",
        exp2["sha256"],
    )

    print()

    print(
        "Experiment 3 SHA-256:"
    )

    print(
        " ",
        exp3["sha256"],
    )

    print()

    print(
        "Freeze manifest:"
    )

    print(
        f"  {output_path}"
    )

    print()

    print(
        "Freeze manifest SHA-256:"
    )

    print(
        f"  {manifest_hash}"
    )

    print()

    print(
        "PHASE 5 FREEZE STATUS: PASS"
    )

    print()

    print(
        "No normalization, model training, "
        "hyperparameter tuning, modality "
        "comparison, balanced accuracy, "
        "or macro-F1 was computed."
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            "\nPHASE 5 FREEZE FAILED\n"
            f"{type(exc).__name__}: "
            f"{exc}",
            file=sys.stderr,
        )

        sys.exit(1)