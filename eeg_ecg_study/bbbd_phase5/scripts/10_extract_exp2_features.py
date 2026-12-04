"""
Phase 5 — Experiment 2 bulk feature extraction.

Expected:
25 participants × 2 conditions × 5 videos = 250 rows.

This script:
- uses the frozen shared extraction pipeline,
- preserves every expected trial,
- writes detailed QC,
- writes the final Exp2 feature table ONLY if all 250 trials pass,
- performs no normalization,
- performs no condition-distribution analysis,
- performs no model training or performance analysis.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

SRC_DIR = (
    PROJECT_ROOT
    / "src"
)

sys.path.insert(
    0,
    str(SRC_DIR),
)

from bbbd_phase5.feature_pipeline import (  # noqa: E402
    FeatureExtractor,
)


EXPERIMENT = "2"

SESSION_TO_CONDITION = {
    "ses-01": "Attend",
    "ses-02": "Distract",
}


def sha256_file(
    path: Path,
) -> str:

    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as file:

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


def main() -> None:

    extractor = FeatureExtractor(
        PROJECT_ROOT
    )

    config = (
        extractor.feature_config
    )

    exp_config = (
        config[
            "experiments"
        ][
            EXPERIMENT
        ]
    )

    participants = (
        exp_config[
            "frozen_participants"
        ]
    )

    videos = int(
        exp_config[
            "expected_videos_per_condition"
        ]
    )

    expected_rows = int(
        exp_config[
            "expected_feature_rows"
        ]
    )

    feature_rows = []
    qc_rows = []

    print("=" * 78)
    print(
        "PHASE 5 — EXPERIMENT 2 "
        "BULK FEATURE EXTRACTION"
    )
    print("=" * 78)

    print(
        f"Frozen participants: "
        f"{len(participants)}"
    )

    print(
        f"Videos per condition: "
        f"{videos}"
    )

    print(
        f"Expected rows: "
        f"{expected_rows}"
    )

    print()

    processed = 0

    for participant in participants:

        print(
            f"Processing {participant}..."
        )

        for session in [
            "ses-01",
            "ses-02",
        ]:

            condition = (
                SESSION_TO_CONDITION[
                    session
                ]
            )

            for stimulus_number in range(
                1,
                videos + 1,
            ):

                stimulus = (
                    f"stim"
                    f"{stimulus_number:02d}"
                )

                trial_label = (
                    f"Stim-"
                    f"{stimulus_number:02d}"
                )

                processed += 1

                base_metadata = {
                    "participant_id": (
                        participant
                    ),
                    "experiment": 2,
                    "session": session,
                    "condition": (
                        condition
                    ),
                    "trial": (
                        trial_label
                    ),
                }

                try:

                    (
                        features,
                        qc,
                    ) = (
                        extractor
                        .extract_trial(
                            experiment=(
                                EXPERIMENT
                            ),
                            participant=(
                                participant
                            ),
                            session=session,
                            stimulus=stimulus,
                        )
                    )

                    feature_row = {
                        **base_metadata,
                        "window_start_s": (
                            qc[
                                "window_start_s"
                            ]
                        ),
                        "window_end_s": (
                            qc[
                                "window_end_s"
                            ]
                        ),
                        "common_duration_s": (
                            qc[
                                "common_duration_s"
                            ]
                        ),
                        "feature_qc_status": (
                            "PASS"
                        ),
                        **features,
                    }

                    feature_rows.append(
                        feature_row
                    )

                    qc_rows.append(
                        {
                            **base_metadata,
                            **qc,
                            "failure_reason": "",
                        }
                    )

                except Exception as exc:

                    qc_rows.append(
                        {
                            **base_metadata,
                            "qc_status": "FAIL",
                            "failure_reason": (
                                f"{type(exc).__name__}: "
                                f"{exc}"
                            ),
                        }
                    )

    # =====================================================
    # BUILD QC TABLE
    # =====================================================

    qc_df = pd.DataFrame(
        qc_rows
    )

    if len(
        qc_df
    ) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} "
            f"QC rows, generated "
            f"{len(qc_df)}."
        )

    pass_count = int(
        (
            qc_df[
                "qc_status"
            ]
            == "PASS"
        ).sum()
    )

    fail_count = int(
        (
            qc_df[
                "qc_status"
            ]
            == "FAIL"
        ).sum()
    )

    output_qc_dir = (
        PROJECT_ROOT
        / "outputs"
        / "qc"
    )

    output_feature_dir = (
        PROJECT_ROOT
        / "outputs"
        / "features"
    )

    output_log_dir = (
        PROJECT_ROOT
        / "outputs"
        / "logs"
    )

    for directory in [
        output_qc_dir,
        output_feature_dir,
        output_log_dir,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    qc_path = (
        output_qc_dir
        / "exp2_feature_extraction_qc.csv"
    )

    feature_path = (
        output_feature_dir
        / "exp2_features.csv"
    )

    summary_path = (
        output_log_dir
        / "exp2_feature_extraction_summary.json"
    )

    qc_df.to_csv(
        qc_path,
        index=False,
    )

    # Prevent accidental use of a stale
    # feature table after a failed rerun.
    if feature_path.exists():
        feature_path.unlink()

    final_table_written = False
    feature_sha256 = None

    # =====================================================
    # FINAL TABLE VALIDATION
    # =====================================================

    validation = {
        "expected_rows": (
            expected_rows
        ),
        "qc_rows": int(
            len(
                qc_df
            )
        ),
        "pass": pass_count,
        "fail": fail_count,
        "expected_participants": (
            len(
                participants
            )
        ),
        "expected_rows_per_participant": (
            videos * 2
        ),
        "expected_attend_rows": (
            len(participants)
            * videos
        ),
        "expected_distract_rows": (
            len(participants)
            * videos
        ),
    }

    if fail_count == 0:

        features_df = pd.DataFrame(
            feature_rows
        )

        if (
            len(
                features_df
            )
            != expected_rows
        ):
            raise RuntimeError(
                "Feature-row count does not "
                "equal expected count."
            )

        key_columns = [
            "participant_id",
            "experiment",
            "session",
            "trial",
        ]

        duplicate_keys = int(
            features_df
            .duplicated(
                subset=key_columns
            )
            .sum()
        )

        participant_counts = (
            features_df
            .groupby(
                "participant_id"
            )
            .size()
        )

        bad_participant_counts = (
            participant_counts[
                participant_counts
                != videos * 2
            ]
        )

        condition_counts = (
            features_df[
                "condition"
            ]
            .value_counts()
            .to_dict()
        )

        predictor_columns = (
            extractor.feature_order
            + [
                "mean_hr",
                "rmssd",
                "sdnn",
            ]
        )

        predictor_matrix = (
            features_df[
                predictor_columns
            ]
            .to_numpy(
                dtype=float
            )
        )

        all_predictors_finite = bool(
            np.isfinite(
                predictor_matrix
            ).all()
        )

        validation.update(
            {
                "duplicate_trial_keys": (
                    duplicate_keys
                ),
                "participant_row_counts": {
                    key: int(
                        value
                    )
                    for (
                        key,
                        value,
                    )
                    in participant_counts
                    .to_dict()
                    .items()
                },
                "bad_participant_count_entries": {
                    key: int(
                        value
                    )
                    for (
                        key,
                        value,
                    )
                    in bad_participant_counts
                    .to_dict()
                    .items()
                },
                "condition_counts": {
                    key: int(
                        value
                    )
                    for (
                        key,
                        value,
                    )
                    in condition_counts
                    .items()
                },
                "predictor_columns": (
                    predictor_columns
                ),
                "predictor_count": int(
                    len(
                        predictor_columns
                    )
                ),
                "all_predictors_finite": (
                    all_predictors_finite
                ),
            }
        )

        structural_pass = (
            duplicate_keys == 0
            and len(
                bad_participant_counts
            ) == 0
            and condition_counts.get(
                "Attend",
                0,
            )
            == (
                len(participants)
                * videos
            )
            and condition_counts.get(
                "Distract",
                0,
            )
            == (
                len(participants)
                * videos
            )
            and len(
                predictor_columns
            )
            == 15
            and all_predictors_finite
        )

        validation[
            "structural_validation_pass"
        ] = structural_pass

        if structural_pass:

            features_df.to_csv(
                feature_path,
                index=False,
            )

            feature_sha256 = (
                sha256_file(
                    feature_path
                )
            )

            final_table_written = True

        else:

            raise RuntimeError(
                "Experiment 2 structural "
                "validation failed."
            )

    else:

        validation[
            "structural_validation_pass"
        ] = False

    # =====================================================
    # SUMMARY
    # =====================================================

    summary = {
        "phase": (
            "Phase 5 — Local Data "
            "Pipeline Implementation"
        ),
        "step": (
            "Experiment 2 bulk "
            "feature extraction"
        ),
        "status": (
            "PENDING REVIEW"
        ),
        "experiment": 2,
        "frozen_n": int(
            exp_config[
                "frozen_n"
            ]
        ),
        "normalization_applied": False,
        "model_training_performed": False,
        "condition_distribution_analysis_performed": False,
        "feature_selection_performed": False,
        "validation": validation,
        "outputs": {
            "qc_csv": str(
                qc_path
            ),
            "feature_csv": (
                str(
                    feature_path
                )
                if final_table_written
                else None
            ),
            "feature_csv_sha256": (
                feature_sha256
            ),
        },
        "important_note": (
            "No normalization, condition "
            "feature-distribution comparison, "
            "modality comparison, model "
            "training, balanced accuracy, "
            "or macro-F1 was computed."
        ),
    }

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    # =====================================================
    # TERMINAL REPORT
    # =====================================================

    print()
    print("=" * 78)
    print(
        "EXPERIMENT 2 EXTRACTION COMPLETE"
    )
    print("=" * 78)

    print(
        f"Expected rows: "
        f"{expected_rows}"
    )

    print(
        f"QC rows: "
        f"{len(qc_df)}"
    )

    print(
        f"PASS: {pass_count}"
    )

    print(
        f"FAIL: {fail_count}"
    )

    print()

    if fail_count == 0:

        print(
            "Condition rows:"
        )

        print(
            "  Attend:",
            validation[
                "condition_counts"
            ].get(
                "Attend",
                0,
            ),
        )

        print(
            "  Distract:",
            validation[
                "condition_counts"
            ].get(
                "Distract",
                0,
            ),
        )

        print(
            "Duplicate trial keys:",
            validation[
                "duplicate_trial_keys"
            ],
        )

        print(
            "Predictor count:",
            validation[
                "predictor_count"
            ],
        )

        print(
            "All predictors finite:",
            validation[
                "all_predictors_finite"
            ],
        )

        print(
            "Structural validation:",
            (
                "PASS"
                if validation[
                    "structural_validation_pass"
                ]
                else "FAIL"
            ),
        )

    else:

        print(
            "FAILED TRIALS:"
        )

        failed = qc_df[
            qc_df[
                "qc_status"
            ]
            == "FAIL"
        ]

        for _, row in (
            failed.iterrows()
        ):

            print(
                f"  {row['participant_id']} | "
                f"{row['session']} | "
                f"{row['trial']} | "
                f"{row['failure_reason']}"
            )

    print()

    print(
        f"QC CSV: {qc_path}"
    )

    print(
        f"Feature CSV: "
        f"{feature_path if final_table_written else 'NOT WRITTEN'}"
    )

    print(
        f"Summary: {summary_path}"
    )

    if feature_sha256:

        print(
            "Feature CSV SHA-256:"
        )

        print(
            f"  {feature_sha256}"
        )

    print()

    print(
        "No normalization or model "
        "performance was computed."
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            "\nEXPERIMENT 2 BULK "
            "EXTRACTION FAILED\n"
            f"{type(exc).__name__}: "
            f"{exc}",
            file=sys.stderr,
        )

        sys.exit(1)