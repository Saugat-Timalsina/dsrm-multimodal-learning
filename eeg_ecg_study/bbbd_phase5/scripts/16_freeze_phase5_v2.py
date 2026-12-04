from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd


ROOT = Path(
    r"."
)

FEATURE_DIR = (
    ROOT
    / "outputs"
    / "features_v2"
)

QC_DIR = (
    ROOT
    / "outputs"
    / "qc_v2"
)

LOG_DIR = (
    ROOT
    / "outputs"
    / "logs_v2"
)

AMENDMENT_DIR = (
    ROOT
    / "outputs"
    / "amendment_eeg_source"
)

CONFIG_PATH = (
    ROOT
    / "config"
    / "eeg_feature_extraction_v2.json"
)

INDEPENDENT_QC_PATH = (
    LOG_DIR
    / "phase5_v2_independent_qc.json"
)

EXTRACTION_SUMMARY_PATH = (
    LOG_DIR
    / "phase5_v2_feature_extraction_summary.json"
)

EXCLUSION_PATH = (
    QC_DIR
    / "phase5_v2_exclusions.csv"
)

SOURCE_AUDIT_SUMMARY_PATH = (
    AMENDMENT_DIR
    / "eeg_source_sensitivity_summary.json"
)

SOURCE_DECISION_PATH = (
    ROOT
    / "PHASE5_V2_EEG_SOURCE_DECISION.md"
)

BAND_DECISION_PATH = (
    ROOT
    / "PHASE5_V2_BAND_INTEGRATION_DECISION.md"
)

V1_FREEZE_PATH = (
    ROOT
    / "archive"
    / "phase5_v1_non_derivative"
    / "phase5_feature_table_freeze.json"
)

EXP2_PATH = (
    FEATURE_DIR
    / "exp2_features_v2.csv"
)

EXP3_PATH = (
    FEATURE_DIR
    / "exp3_features_v2.csv"
)

FINAL_MANIFEST_PATH = (
    LOG_DIR
    / "phase5_v2_final_scientific_freeze.json"
)

FINAL_NOTE_PATH = (
    ROOT
    / "PHASE5_V2_FINAL_FREEZE.md"
)


EEG_FEATURES = [
    f"eeg_{band}_{region}_log10_power"
    for band in [
        "theta",
        "alpha",
        "beta",
    ]
    for region in [
        "frontal",
        "central",
        "parietal",
        "occipital",
    ]
]


ECG_FEATURES = [
    "mean_hr",
    "rmssd",
    "sdnn",
]


PREDICTORS = (
    EEG_FEATURES
    + ECG_FEATURES
)


def sha256(path):

    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as file:

        for chunk in iter(
            lambda: file.read(
                1024 * 1024
            ),
            b"",
        ):

            digest.update(
                chunk
            )

    return digest.hexdigest()


def require_file(
    path,
    description,
):

    if not path.exists():

        raise FileNotFoundError(
            f"Required {description} "
            f"not found: {path}"
        )


def load_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def validate_feature_table(
    dataframe,
    experiment,
):

    if experiment == 2:

        expected_rows = 250
        expected_participants = 25

        expected_conditions = {
            "Attend": 125,
            "Distract": 125,
        }

    else:

        expected_rows = 214
        expected_participants = 18

        expected_conditions = {
            "Attend": 107,
            "Distract": 107,
        }


    if len(
        dataframe
    ) != expected_rows:

        raise RuntimeError(
            f"Experiment {experiment}: "
            "unexpected row count."
        )


    participant_count = (
        dataframe[
            "participant_id"
        ]
        .nunique()
    )


    if (
        participant_count
        != expected_participants
    ):

        raise RuntimeError(
            f"Experiment {experiment}: "
            "unexpected participant count."
        )


    condition_counts = (
        dataframe[
            "condition"
        ]
        .value_counts()
        .to_dict()
    )


    if (
        condition_counts
        != expected_conditions
    ):

        raise RuntimeError(
            f"Experiment {experiment}: "
            "unexpected condition counts."
        )


    missing_predictors = [
        predictor
        for predictor
        in PREDICTORS
        if predictor
        not in dataframe.columns
    ]


    if missing_predictors:

        raise RuntimeError(
            f"Experiment {experiment}: "
            "missing predictors: "
            f"{missing_predictors}"
        )


    duplicate_count = int(
        dataframe.duplicated(
            subset=[
                "participant_id",
                "experiment",
                "session",
                "condition",
                "trial",
            ]
        ).sum()
    )


    if duplicate_count != 0:

        raise RuntimeError(
            f"Experiment {experiment}: "
            "duplicate trial keys found."
        )


    return {
        "rows":
            int(
                len(
                    dataframe
                )
            ),

        "participants":
            int(
                participant_count
            ),

        "condition_counts":
            condition_counts,

        "predictor_count":
            len(
                PREDICTORS
            ),

        "duplicate_trial_keys":
            duplicate_count,
    }


def main():

    print(
        "=" * 76
    )

    print(
        "PHASE 5 V2 — "
        "FINAL SCIENTIFIC FREEZE"
    )

    print(
        "=" * 76
    )


    required_files = [
        (
            EXP2_PATH,
            "Experiment 2 V2 feature table",
        ),
        (
            EXP3_PATH,
            "Experiment 3 V2 feature table",
        ),
        (
            CONFIG_PATH,
            "V2 EEG config",
        ),
        (
            INDEPENDENT_QC_PATH,
            "independent V2 QC report",
        ),
        (
            EXTRACTION_SUMMARY_PATH,
            "V2 extraction summary",
        ),
        (
            EXCLUSION_PATH,
            "V2 exclusion log",
        ),
        (
            SOURCE_AUDIT_SUMMARY_PATH,
            "EEG source-sensitivity audit",
        ),
        (
            SOURCE_DECISION_PATH,
            "EEG-source amendment decision",
        ),
        (
            BAND_DECISION_PATH,
            "band-integration decision",
        ),
    ]


    for (
        path,
        description,
    ) in required_files:

        require_file(
            path,
            description,
        )

        print(
            f"PASS | {description} exists"
        )


    independent_qc = (
        load_json(
            INDEPENDENT_QC_PATH
        )
    )


    if (
        independent_qc.get(
            "status"
        )
        != "PASS"
    ):

        raise RuntimeError(
            "Independent Phase 5 V2 "
            "QC status is not PASS."
        )


    print(
        "PASS | independent V2 QC = PASS"
    )


    config = (
        load_json(
            CONFIG_PATH
        )
    )


    source_audit = (
        load_json(
            SOURCE_AUDIT_SUMMARY_PATH
        )
    )


    extraction_summary = (
        load_json(
            EXTRACTION_SUMMARY_PATH
        )
    )


    exp2 = pd.read_csv(
        EXP2_PATH
    )

    exp3 = pd.read_csv(
        EXP3_PATH
    )


    exp2_validation = (
        validate_feature_table(
            exp2,
            2,
        )
    )


    exp3_validation = (
        validate_feature_table(
            exp3,
            3,
        )
    )


    print(
        "PASS | Experiment 2 "
        "freeze structure validated"
    )

    print(
        "PASS | Experiment 3 "
        "freeze structure validated"
    )


    exclusions = pd.read_csv(
        EXCLUSION_PATH
    )


    if len(
        exclusions
    ) != 2:

        raise RuntimeError(
            "Expected exactly two "
            "V2 exclusion rows."
        )


    if (
        set(
            exclusions[
                "participant_id"
            ]
        )
        != {
            "sub-17"
        }
    ):

        raise RuntimeError(
            "Unexpected excluded "
            "participant."
        )


    if (
        set(
            exclusions[
                "session"
            ]
        )
        != {
            "ses-01",
            "ses-02",
        }
    ):

        raise RuntimeError(
            "Expected sub-17 paired "
            "session exclusion."
        )


    if (
        set(
            exclusions[
                "condition"
            ]
        )
        != {
            "Attend",
            "Distract",
        }
    ):

        raise RuntimeError(
            "Expected one Attend and "
            "one Distract exclusion."
        )


    print(
        "PASS | matched Exp3 "
        "sub-17 Stim-02 exclusion verified"
    )


    exp2_sha = sha256(
        EXP2_PATH
    )

    exp3_sha = sha256(
        EXP3_PATH
    )

    config_sha = sha256(
        CONFIG_PATH
    )

    qc_sha = sha256(
        INDEPENDENT_QC_PATH
    )

    extraction_summary_sha = sha256(
        EXTRACTION_SUMMARY_PATH
    )

    exclusion_sha = sha256(
        EXCLUSION_PATH
    )

    source_audit_sha = sha256(
        SOURCE_AUDIT_SUMMARY_PATH
    )

    source_decision_sha = sha256(
        SOURCE_DECISION_PATH
    )

    band_decision_sha = sha256(
        BAND_DECISION_PATH
    )


    if V1_FREEZE_PATH.exists():

        v1_freeze_sha = sha256(
            V1_FREEZE_PATH
        )

    else:

        v1_freeze_sha = None


    manifest = {

        "phase":
            "Phase 5 V2",

        "freeze_status":
            "FINAL SCIENTIFIC FREEZE",

        "purpose":
            (
                "Final pre-modeling "
                "feature-table freeze "
                "for Phase 6 empirical "
                "analysis."
            ),

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "supersedes":
            {
                "phase5_v1_status":
                    (
                        "SUPERSEDED — "
                        "PRE-SOURCE-VALIDATION "
                        "FREEZE"
                    ),

                "phase5_v1_freeze_manifest":
                    str(
                        V1_FREEZE_PATH
                    ),

                "phase5_v1_manifest_sha256":
                    v1_freeze_sha,

                "reason":
                    (
                        "Condition-blind EEG "
                        "source audit demonstrated "
                        "that released derivative "
                        "and non-derivative EEG "
                        "were not analytically "
                        "equivalent for the frozen "
                        "EEG features. V2 therefore "
                        "uses released derivative "
                        "EEG and corrects the "
                        "band-integration boundary "
                        "implementation before "
                        "final model evaluation."
                    ),
            },

        "analysis_structure":
            {
                "primary_experiments":
                    [
                        2,
                        3,
                    ],

                "experiments_analyzed_separately":
                    True,

                "pooled_analysis":
                    (
                        "secondary robustness "
                        "analysis only"
                    ),

                "target":
                    (
                        "Attend vs. Distract "
                        "experimental condition"
                    ),

                "construct_warning":
                    (
                        "Condition is confounded "
                        "with session order, "
                        "repeated video exposure, "
                        "habituation, and concurrent "
                        "descending-subtraction task."
                    ),
            },

        "experiment_2":
            {
                **exp2_validation,

                "videos_per_participant":
                    5,

                "feature_table":
                    str(
                        EXP2_PATH
                    ),

                "feature_table_sha256":
                    exp2_sha,
            },

        "experiment_3":
            {
                **exp3_validation,

                "usual_videos_per_participant":
                    6,

                "sub17_retained_videos":
                    5,

                "feature_table":
                    str(
                        EXP3_PATH
                    ),

                "feature_table_sha256":
                    exp3_sha,

                "amendment":
                    (
                        "sub-17 Stim-02 "
                        "excluded from both "
                        "Attend and Distract "
                        "to preserve matched "
                        "stimulus/condition balance "
                        "after one derivative EEG "
                        "file was found missing."
                    ),
            },

        "eeg":
            {
                "source":
                    (
                        "released derivative "
                        "EEG BDF"
                    ),

                "sampling_rate_hz":
                    128.0,

                "channels":
                    64,

                "window_seconds":
                    120.0,

                "samples_per_window":
                    15360,

                "welch":
                    {
                        "window":
                            "hann",

                        "nperseg":
                            512,

                        "noverlap":
                            256,

                        "nfft":
                            512,

                        "frequency_resolution_hz":
                            0.25,
                    },

                "bands_hz":
                    {
                        "theta":
                            [
                                4.0,
                                8.0,
                            ],

                        "alpha":
                            [
                                8.0,
                                13.0,
                            ],

                        "beta":
                            [
                                13.0,
                                30.0,
                            ],
                    },

                "band_integration":
                    (
                        "complete inclusive "
                        "frequency interval "
                        "with trapezoidal "
                        "integration"
                    ),

                "feature_count":
                    12,

                "feature_construction":
                    (
                        "absolute band power "
                        "computed channel-wise; "
                        "log10 transformation "
                        "applied channel-wise; "
                        "log powers averaged "
                        "within frozen frontal, "
                        "central, parietal, and "
                        "occipital regions"
                    ),
            },

        "ecg":
            {
                "feature_count":
                    3,

                "features":
                    [
                        "mean_hr",
                        "rmssd",
                        "sdnn",
                    ],

                "carry_forward_rule":
                    (
                        "V1 validated ECG "
                        "features retained for "
                        "V2 rows; independent "
                        "QC verified numerical "
                        "identity within "
                        "absolute tolerance 1e-12."
                    ),
            },

        "fusion":
            {
                "type":
                    (
                        "early feature-level "
                        "concatenation"
                    ),

                "predictor_count":
                    15,
            },

        "phase6_constraints":
            {
                "models":
                    [
                        "SVM",
                        "Random Forest",
                        "kNN",
                    ],

                "evaluation":
                    (
                        "subject-independent "
                        "nested LOSO"
                    ),

                "primary_metrics":
                    [
                        "balanced accuracy",
                        "macro-F1",
                    ],

                "normalization":
                    (
                        "fit StandardScaler "
                        "only on training "
                        "participants within "
                        "each relevant fold"
                    ),

                "restart_required":
                    True,

                "preliminary_phase6_scores":
                    (
                        "engineering diagnostics "
                        "only; not research results "
                        "and not reusable for "
                        "hyperparameter selection"
                    ),
            },

        "performance_independence":
            {
                "condition_distribution_used_for_amendment":
                    False,

                "outer_test_performance_used_for_amendment":
                    False,

                "model_results_used_for_source_choice":
                    False,
            },

        "source_audit":
            {
                "rows_scheduled":
                    source_audit.get(
                        "rows_scheduled"
                    ),

                "successful_pairs":
                    source_audit.get(
                        "pair_comparison_pass_count"
                    ),

                "missing_derivative_count":
                    source_audit.get(
                        "missing_derivative_count"
                    ),

                "failed_comparisons":
                    source_audit.get(
                        "failed_comparison_count"
                    ),

                "v1_reproduction":
                    source_audit.get(
                        "raw_v1_reproduction"
                    ),

                "summary_path":
                    str(
                        SOURCE_AUDIT_SUMMARY_PATH
                    ),

                "summary_sha256":
                    source_audit_sha,
            },

        "qc":
            {
                "independent_qc_status":
                    independent_qc.get(
                        "status"
                    ),

                "independent_qc_path":
                    str(
                        INDEPENDENT_QC_PATH
                    ),

                "independent_qc_sha256":
                    qc_sha,

                "feature_extraction_summary":
                    str(
                        EXTRACTION_SUMMARY_PATH
                    ),

                "feature_extraction_summary_sha256":
                    extraction_summary_sha,

                "exclusion_log":
                    str(
                        EXCLUSION_PATH
                    ),

                "exclusion_log_sha256":
                    exclusion_sha,
            },

        "amendment_records":
            {
                "eeg_source_decision":
                    {
                        "path":
                            str(
                                SOURCE_DECISION_PATH
                            ),

                        "sha256":
                            source_decision_sha,
                    },

                "band_integration_decision":
                    {
                        "path":
                            str(
                                BAND_DECISION_PATH
                            ),

                        "sha256":
                            band_decision_sha,
                    },

                "config":
                    {
                        "path":
                            str(
                                CONFIG_PATH
                            ),

                        "sha256":
                            config_sha,
                    },
            },

        "prohibited_post_freeze_changes":
            [
                (
                    "Do not change EEG source "
                    "in response to model "
                    "performance."
                ),
                (
                    "Do not change EEG bands, "
                    "regions, window duration, "
                    "or feature definitions "
                    "after viewing results."
                ),
                (
                    "Do not alter ECG QC "
                    "thresholds after viewing "
                    "performance."
                ),
                (
                    "Do not alter the V2 row "
                    "set after viewing "
                    "performance."
                ),
                (
                    "Do not expand model "
                    "hyperparameter grids based "
                    "on outer-test results."
                ),
            ],

        "change_control":
            (
                "Any future genuine data or "
                "implementation error must be "
                "documented prospectively as "
                "a versioned correction with "
                "a new manifest. Performance "
                "alone is never a valid reason "
                "to modify the frozen pipeline."
            ),

        "dsrm_scope":
            (
                "The empirical ML study "
                "evaluates offline "
                "physiological state-estimation "
                "components and modality "
                "contribution. It does not "
                "validate a real-time "
                "closed-loop adaptive-learning "
                "system."
            ),
    }


    with FINAL_MANIFEST_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )


    manifest_sha = sha256(
        FINAL_MANIFEST_PATH
    )


    final_note = f"""# Phase 5 V2 — Final Scientific Freeze

## Status

**FINAL SCIENTIFIC FREEZE — READY FOR PHASE 6**

Phase 5 V2 supersedes the earlier Phase 5 V1 non-derivative EEG
implementation.

## Frozen Empirical Inputs

### Experiment 2

- Participants: 25
- Rows: 250
- Attend: 125
- Distract: 125
- EEG source: released derivative EEG BDF
- Feature-table SHA-256:
  `{exp2_sha}`

### Experiment 3

- Participants: 18
- Rows: 214
- Attend: 107
- Distract: 107
- EEG source: released derivative EEG BDF
- sub-17 Stim-02 excluded from both conditions
- Feature-table SHA-256:
  `{exp3_sha}`

## Frozen Features

EEG:
- 12 regional log-band-power features
- theta: 4–8 Hz
- alpha: 8–13 Hz
- beta: 13–30 Hz
- full inclusive band integration
- frontal, central, parietal, occipital regions

ECG:
- mean HR
- RMSSD
- SDNN

Fusion:
- early feature-level concatenation
- 15 total predictors

## Evaluation

Phase 6 restarts from scratch.

Models:
- SVM
- Random Forest
- kNN

Evaluation:
- nested subject-independent LOSO
- balanced accuracy
- macro-F1

All preliminary Phase 6 engineering-validation scores are excluded from
the empirical results and must not be reused for final hyperparameter
selection.

## Construct Validity

Attend/Distract represents the BBBD experimental condition.

Attentive always occurs before Distracted, and Distracted involves
repeated viewing plus the descending-subtraction task. Therefore the
target is inseparable from repetition, session-order, habituation, and
arithmetic-task effects.

## DSRM Scope

The offline archival-data experiment evaluates physiological
state-estimation components and multimodal feasibility. It does not
validate a real-time closed-loop adaptive-learning system.

## Final Manifest

`{FINAL_MANIFEST_PATH}`

Manifest SHA-256:

`{manifest_sha}`
"""


    FINAL_NOTE_PATH.write_text(
        final_note,
        encoding="utf-8",
    )


    print()

    print(
        "=" * 76
    )

    print(
        "PHASE 5 V2 FINAL "
        "SCIENTIFIC FREEZE: COMPLETE"
    )

    print(
        "=" * 76
    )


    print(
        "Experiment 2 rows:",
        exp2_validation[
            "rows"
        ],
    )

    print(
        "Experiment 2 participants:",
        exp2_validation[
            "participants"
        ],
    )

    print(
        "Experiment 2 SHA-256:",
        exp2_sha,
    )


    print()

    print(
        "Experiment 3 rows:",
        exp3_validation[
            "rows"
        ],
    )

    print(
        "Experiment 3 participants:",
        exp3_validation[
            "participants"
        ],
    )

    print(
        "Experiment 3 SHA-256:",
        exp3_sha,
    )


    print()

    print(
        "Final manifest:",
        FINAL_MANIFEST_PATH,
    )

    print(
        "Manifest SHA-256:",
        manifest_sha,
    )


    print()

    print(
        "Final freeze note:",
        FINAL_NOTE_PATH,
    )


    print()

    print(
        "STATUS: READY TO RESTART "
        "PHASE 6 FROM SCRATCH"
    )


if __name__ == "__main__":

    main()