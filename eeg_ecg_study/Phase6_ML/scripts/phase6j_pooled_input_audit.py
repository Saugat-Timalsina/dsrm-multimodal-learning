from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


EXPECTED_MANIFEST_SHA256 = (
    "94d21acc379ea5f70e87ac70878768857a882aa2862874d4069074f142f642e3"
)

EEG_FEATURES = [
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
]

ECG_FEATURES = [
    "mean_hr",
    "rmssd",
    "sdnn",
]

PREDICTORS = (
    EEG_FEATURES
    +
    ECG_FEATURES
)

EXPECTED = {
    2: {
        "rows": 250,
        "participants": 25,
        "attend": 125,
        "distract": 125,
    },
    3: {
        "rows": 214,
        "participants": 18,
        "attend": 107,
        "distract": 107,
    },
}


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


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Phase 6J Step 1 pooled-input and "
            "cross-experiment participant-identity audit. "
            "No model fitting or performance analysis."
        )
    )

    parser.add_argument(
        "--exp2",
        required=True,
        help="Frozen Experiment 2 V2 feature CSV",
    )

    parser.add_argument(
        "--exp3",
        required=True,
        help="Frozen Experiment 3 V2 feature CSV",
    )

    parser.add_argument(
        "--freeze-manifest",
        required=True,
        help="Phase 5 V2 final scientific freeze JSON",
    )

    parser.add_argument(
        "--primary-freeze",
        required=True,
        help="Phase 6I primary-results freeze JSON",
    )

    parser.add_argument(
        "--outdir",
        required=True,
        help="Phase 6J Step 1 output directory",
    )

    args = parser.parse_args()

    exp2_path = Path(args.exp2)
    exp3_path = Path(args.exp3)
    freeze_path = Path(
        args.freeze_manifest
    )
    primary_freeze_path = Path(
        args.primary_freeze
    )
    outdir = Path(args.outdir)

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with freeze_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        freeze = json.load(f)

    with primary_freeze_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        primary_freeze = json.load(f)

    exp2_hash = sha256_file(
        exp2_path
    )
    exp3_hash = sha256_file(
        exp3_path
    )
    manifest_hash = sha256_file(
        freeze_path
    )

    expected_exp2_hash = (
        freeze[
            "experiment_2"
        ][
            "feature_table_sha256"
        ]
    )

    expected_exp3_hash = (
        freeze[
            "experiment_3"
        ][
            "feature_table_sha256"
        ]
    )

    exp2 = pd.read_csv(
        exp2_path
    )

    exp3 = pd.read_csv(
        exp3_path
    )

    required_columns = {
        "participant_id",
        "session",
        "condition",
        "trial",
        *PREDICTORS,
    }

    for exp_num, df in [
        (2, exp2),
        (3, exp3),
    ]:

        missing = sorted(
            required_columns.difference(
                df.columns
            )
        )

        if missing:
            raise RuntimeError(
                f"Experiment {exp_num} "
                f"missing required columns: "
                f"{missing}"
            )

    # ---------------------------------------------
    # Normalize participant IDs as strings.
    # ---------------------------------------------

    exp2 = exp2.copy()
    exp3 = exp3.copy()

    exp2[
        "participant_id"
    ] = (
        exp2[
            "participant_id"
        ]
        .astype(str)
    )

    exp3[
        "participant_id"
    ] = (
        exp3[
            "participant_id"
        ]
        .astype(str)
    )

    # ---------------------------------------------
    # Cross-experiment raw-ID overlap audit.
    # ---------------------------------------------

    exp2_ids = set(
        exp2[
            "participant_id"
        ]
        .unique()
    )

    exp3_ids = set(
        exp3[
            "participant_id"
        ]
        .unique()
    )

    overlapping_raw_ids = sorted(
        exp2_ids.intersection(
            exp3_ids
        )
    )

    # The available Phase 6 analysis tables do not
    # encode a verified cross-experiment person map.
    # Therefore we record identity equivalence as
    # unresolved rather than assuming same/different.
    identity_status = (
        "UNRESOLVED_FROM_AVAILABLE_RECORD"
    )

    # ---------------------------------------------
    # Create experiment-qualified group IDs.
    # ---------------------------------------------

    exp2[
        "source_experiment"
    ] = 2

    exp3[
        "source_experiment"
    ] = 3

    exp2[
        "pooled_group_id"
    ] = (
        "exp2::"
        +
        exp2[
            "participant_id"
        ]
    )

    exp3[
        "pooled_group_id"
    ] = (
        "exp3::"
        +
        exp3[
            "participant_id"
        ]
    )

    pooled = pd.concat(
        [
            exp2,
            exp3,
        ],
        ignore_index=True,
        sort=False,
    )

    # ---------------------------------------------
    # Frozen structural checks.
    # ---------------------------------------------

    exp2_counts = (
        exp2[
            "condition"
        ]
        .value_counts()
        .to_dict()
    )

    exp3_counts = (
        exp3[
            "condition"
        ]
        .value_counts()
        .to_dict()
    )

    pooled_counts = (
        pooled[
            "condition"
        ]
        .value_counts()
        .to_dict()
    )

    duplicate_key_columns = [
        "pooled_group_id",
        "session",
        "condition",
        "trial",
    ]

    duplicate_count = int(
        pooled.duplicated(
            duplicate_key_columns
        ).sum()
    )

    checks = [
        (
            "Phase 6I primary results gate is PASS",
            primary_freeze.get(
                "gate"
            )
            ==
            "PASS",
        ),

        (
            "Phase 6I primary results are frozen",
            primary_freeze.get(
                "freeze_status"
            )
            ==
            "PRIMARY RESULTS FROZEN",
        ),

        (
            "Phase 6I reports no pooled analysis yet",
            primary_freeze.get(
                "secondary_pooled_analysis_performed"
            )
            is False,
        ),

        (
            "Experiment 2 frozen hash matches",
            exp2_hash
            ==
            expected_exp2_hash,
        ),

        (
            "Experiment 3 frozen hash matches",
            exp3_hash
            ==
            expected_exp3_hash,
        ),

        (
            "Phase 5 V2 freeze-manifest hash matches",
            manifest_hash
            ==
            EXPECTED_MANIFEST_SHA256,
        ),

        (
            "Experiment 2 has 250 rows",
            len(exp2)
            ==
            EXPECTED[2]["rows"],
        ),

        (
            "Experiment 3 has 214 rows",
            len(exp3)
            ==
            EXPECTED[3]["rows"],
        ),

        (
            "Experiment 2 has 25 participants",
            exp2[
                "participant_id"
            ].nunique()
            ==
            EXPECTED[2][
                "participants"
            ],
        ),

        (
            "Experiment 3 has 18 participants",
            exp3[
                "participant_id"
            ].nunique()
            ==
            EXPECTED[3][
                "participants"
            ],
        ),

        (
            "Experiment 2 class balance is 125/125",
            exp2_counts.get(
                "Attend",
                0,
            )
            ==
            125
            and
            exp2_counts.get(
                "Distract",
                0,
            )
            ==
            125,
        ),

        (
            "Experiment 3 class balance is 107/107",
            exp3_counts.get(
                "Attend",
                0,
            )
            ==
            107
            and
            exp3_counts.get(
                "Distract",
                0,
            )
            ==
            107,
        ),

        (
            "Pooled table has exactly 464 rows",
            len(pooled)
            ==
            464,
        ),

        (
            "Pooled class balance is 232/232",
            pooled_counts.get(
                "Attend",
                0,
            )
            ==
            232
            and
            pooled_counts.get(
                "Distract",
                0,
            )
            ==
            232,
        ),

        (
            "Pooled table has exactly 43 "
            "experiment-qualified groups",
            pooled[
                "pooled_group_id"
            ].nunique()
            ==
            43,
        ),

        (
            "Experiment-qualified group IDs "
            "are unique across experiments",
            set(
                exp2[
                    "pooled_group_id"
                ].unique()
            ).isdisjoint(
                set(
                    exp3[
                        "pooled_group_id"
                    ].unique()
                )
            ),
        ),

        (
            "No duplicate pooled observation keys",
            duplicate_count
            ==
            0,
        ),

        (
            "Exactly 15 frozen predictors retained",
            len(PREDICTORS)
            ==
            15
            and
            all(
                column
                in
                pooled.columns
                for column
                in PREDICTORS
            ),
        ),

        (
            "Experiment and pooled group identifiers "
            "are metadata, not predictors",
            (
                "source_experiment"
                not in
                PREDICTORS
                and
                "pooled_group_id"
                not in
                PREDICTORS
                and
                "participant_id"
                not in
                PREDICTORS
            ),
        ),
    ]

    structural_gate = (
        "PASS"
        if all(
            ok
            for _, ok
            in checks
        )
        else
        "FAIL"
    )

    # ---------------------------------------------
    # Save derived pooled table.
    # ---------------------------------------------

    pooled_path = (
        outdir
        /
        "phase6j_pooled_features.csv"
    )

    pooled.to_csv(
        pooled_path,
        index=False,
    )

    audit = {
        "phase":
            (
                "6J Step 1 — Pooled Input "
                "and Identity Audit"
            ),

        "structural_gate":
            structural_gate,

        "model_fitting_performed":
            False,

        "performance_analysis_performed":
            False,

        "primary_results_frozen_before_pooling":
            True,

        "input_hashes": {
            "exp2":
                exp2_hash,

            "exp3":
                exp3_hash,

            "phase5_freeze_manifest":
                manifest_hash,

            "phase6i_primary_freeze":
                sha256_file(
                    primary_freeze_path
                ),
        },

        "pooled_structure": {
            "rows":
                int(
                    len(pooled)
                ),

            "attend_rows":
                int(
                    pooled_counts.get(
                        "Attend",
                        0,
                    )
                ),

            "distract_rows":
                int(
                    pooled_counts.get(
                        "Distract",
                        0,
                    )
                ),

            "experiment_qualified_groups":
                int(
                    pooled[
                        "pooled_group_id"
                    ]
                    .nunique()
                ),

            "predictor_count":
                len(PREDICTORS),

            "grouping_rule":
                (
                    "experiment-qualified "
                    "participant ID"
                ),

            "experiment_id_role":
                "metadata only; not predictor",
        },

        "cross_experiment_identity_audit": {
            "raw_id_overlap_count":
                len(
                    overlapping_raw_ids
                ),

            "overlapping_raw_participant_ids":
                overlapping_raw_ids,

            "identity_equivalence_status":
                identity_status,

            "interpretation":
                (
                    "The available analysis record "
                    "does not establish whether "
                    "matching participant IDs across "
                    "Experiments 2 and 3 denote the "
                    "same or different people. "
                    "The prespecified pooled analysis "
                    "uses experiment-qualified groups. "
                    "Potential cross-experiment "
                    "same-person leakage therefore "
                    "cannot be ruled out and must be "
                    "reported as a limitation."
                ),
        },

        "secondary_analysis_boundary":
            (
                "Pooled Exp2+Exp3 analysis is "
                "secondary robustness only and "
                "cannot replace the separate "
                "primary analyses."
            ),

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

        "created_utc":
            utc_now_iso(),
    }

    audit_path = (
        outdir
        /
        "phase6j_identity_audit.json"
    )

    with audit_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            audit,
            f,
            indent=2,
        )

    lines = [
        (
            "PHASE 6J STEP 1 — "
            "POOLED INPUT AND IDENTITY AUDIT"
        ),

        (
            "SECONDARY ROBUSTNESS ANALYSIS "
            "PRE-MODELING CHECK"
        ),

        (
            "NO MODEL FITTING OR PERFORMANCE "
            "ANALYSIS PERFORMED"
        ),

        "=" * 72,
    ]

    for i, (
        name,
        ok,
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
            f"{i:>2}. {name}"
        )

    lines.extend(
        [
            "=" * 72,

            (
                "PHASE 6J STEP 1 "
                "STRUCTURAL GATE: "
                f"{structural_gate}"
            ),

            (
                "RAW PARTICIPANT-ID "
                "OVERLAP COUNT: "
                f"{len(overlapping_raw_ids)}"
            ),

            (
                "CROSS-EXPERIMENT IDENTITY "
                "EQUIVALENCE STATUS: "
                f"{identity_status}"
            ),

            (
                "POOLED GROUPING RULE: "
                "experiment-qualified "
                "participant IDs"
            ),

            (
                "IMPORTANT LIMITATION: "
                "cross-experiment same-person "
                "leakage cannot be ruled out "
                "from the available record."
            ),

            (
                "Pooled feature table: "
                f"{pooled_path}"
            ),

            (
                "Identity audit: "
                f"{audit_path}"
            ),

            (
                "Do not begin pooled modeling "
                "until this audit is reviewed."
            ),
        ]
    )

    report_text = (
        "\n".join(lines)
        +
        "\n"
    )

    report_path = (
        outdir
        /
        "phase6j_step1_validation_report.txt"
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