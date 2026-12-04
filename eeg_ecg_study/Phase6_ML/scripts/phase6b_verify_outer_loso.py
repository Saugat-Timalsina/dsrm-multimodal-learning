from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


EXPECTED = {
    2: {
        "n_rows": 250,
        "n_participants": 25,
        "default_test_rows": 10,
        "default_class_counts": {"Attend": 5, "Distract": 5},
        "special": {},
    },
    3: {
        "n_rows": 214,
        "n_participants": 18,
        "default_test_rows": 12,
        "default_class_counts": {"Attend": 6, "Distract": 6},
        "special": {
            "sub-17": {
                "test_rows": 10,
                "class_counts": {"Attend": 5, "Distract": 5},
            }
        },
    },
}


REQUIRED_COLUMNS = [
    "participant_id",
    "experiment",
    "session",
    "condition",
    "trial",
]


OBSERVATION_KEY = [
    "participant_id",
    "experiment",
    "session",
    "condition",
    "trial",
]


def add_check(checks, number, name, passed, details):
    checks.append(
        {
            "number": number,
            "name": name,
            "status": "PASS" if passed else "FAIL",
            "details": details,
        }
    )


def expected_fold_shape(exp_num, participant_id):
    cfg = EXPECTED[exp_num]

    if participant_id in cfg["special"]:
        special = cfg["special"][participant_id]
        return special["test_rows"], special["class_counts"]

    return cfg["default_test_rows"], cfg["default_class_counts"]


def audit_experiment(csv_path: Path, exp_num: int):

    df = pd.read_csv(csv_path)

    missing_cols = [
        c for c in REQUIRED_COLUMNS
        if c not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Experiment {exp_num}: required columns missing: {missing_cols}"
        )

    df = df.copy()

    # Temporary audit-only row identifier.
    # This is NOT a predictor.
    df["_source_row"] = range(len(df))

    participants = sorted(
        df["participant_id"].astype(str).unique()
    )

    fold_records = []
    assignment_records = []
    held_out_sequence = []

    test_occurrences = {
        int(i): 0
        for i in df["_source_row"]
    }

    for fold_id, participant in enumerate(
        participants,
        start=1,
    ):

        test_mask = (
            df["participant_id"]
            .astype(str)
            .eq(participant)
        )

        train = df.loc[~test_mask].copy()
        test = df.loc[test_mask].copy()

        held_out_sequence.append(participant)

        for row_id in test["_source_row"]:
            test_occurrences[int(row_id)] += 1

        test_subjects = sorted(
            test["participant_id"]
            .astype(str)
            .unique()
        )

        train_subjects = sorted(
            train["participant_id"]
            .astype(str)
            .unique()
        )

        class_counts = (
            test["condition"]
            .value_counts()
            .to_dict()
        )

        expected_rows, expected_classes = (
            expected_fold_shape(
                exp_num,
                participant,
            )
        )

        train_keys = set(
            map(
                tuple,
                train[OBSERVATION_KEY]
                .astype(str)
                .to_numpy(),
            )
        )

        test_keys = set(
            map(
                tuple,
                test[OBSERVATION_KEY]
                .astype(str)
                .to_numpy(),
            )
        )

        overlap_keys = (
            train_keys.intersection(test_keys)
        )

        fold_pass = (
            len(test_subjects) == 1
            and test_subjects[0] == participant
            and participant not in train_subjects
            and len(train_subjects)
            == EXPECTED[exp_num]["n_participants"] - 1
            and len(test) == expected_rows
            and class_counts == expected_classes
            and len(train) + len(test) == len(df)
            and len(overlap_keys) == 0
        )

        fold_records.append(
            {
                "experiment": exp_num,
                "fold_id": fold_id,
                "held_out_participant": participant,
                "train_participants": len(train_subjects),
                "test_participants": len(test_subjects),
                "train_rows": len(train),
                "test_rows": len(test),
                "test_attend": int(
                    class_counts.get("Attend", 0)
                ),
                "test_distract": int(
                    class_counts.get("Distract", 0)
                ),
                "held_out_absent_from_train":
                    participant not in train_subjects,
                "test_contains_only_held_out":
                    test_subjects == [participant],
                "train_test_key_overlap":
                    len(overlap_keys),
                "fold_pass":
                    fold_pass,
            }
        )

        for _, row in test.iterrows():

            assignment_records.append(
                {
                    "experiment": exp_num,
                    "outer_fold_id": fold_id,
                    "held_out_participant":
                        participant,
                    "source_row":
                        int(row["_source_row"]),
                    "participant_id":
                        str(row["participant_id"]),
                    "session":
                        str(row["session"]),
                    "condition":
                        str(row["condition"]),
                    "trial":
                        str(row["trial"]),
                }
            )

    repeated_or_missing_test_rows = [
        row_id
        for row_id, count
        in test_occurrences.items()
        if count != 1
    ]

    summary = {
        "experiment": exp_num,
        "rows": len(df),
        "participants": len(participants),
        "outer_folds": len(fold_records),

        "all_folds_pass":
            all(
                r["fold_pass"]
                for r in fold_records
            ),

        "each_participant_held_out_once":
            (
                len(held_out_sequence)
                == len(set(held_out_sequence))
                == len(participants)
            ),

        "every_row_tested_exactly_once":
            len(
                repeated_or_missing_test_rows
            ) == 0,

        "rows_not_tested_exactly_once":
            repeated_or_missing_test_rows,
    }

    return (
        summary,
        fold_records,
        assignment_records,
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Phase 6B outer LOSO structure "
            "verification. NO MODEL FITTING."
        )
    )

    parser.add_argument(
        "--exp2",
        required=True,
        help="Experiment 2 V2 feature CSV",
    )

    parser.add_argument(
        "--exp3",
        required=True,
        help="Experiment 3 V2 feature CSV",
    )

    parser.add_argument(
        "--outdir",
        required=True,
        help="Output directory for Phase 6B audit",
    )

    args = parser.parse_args()

    exp2_path = Path(args.exp2)
    exp3_path = Path(args.exp3)
    outdir = Path(args.outdir)

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checks = []
    technical_errors = []

    all_fold_records = []
    all_assignments = []

    summaries = {}

    try:

        for exp_num, path in [
            (2, exp2_path),
            (3, exp3_path),
        ]:

            summary, folds, assignments = (
                audit_experiment(
                    path,
                    exp_num,
                )
            )

            summaries[str(exp_num)] = summary

            all_fold_records.extend(
                folds
            )

            all_assignments.extend(
                assignments
            )

    except Exception as exc:
        technical_errors.append(
            str(exc)
        )

    if not technical_errors:

        s2 = summaries["2"]
        s3 = summaries["3"]

        add_check(
            checks,
            1,
            "Experiment 2 outer fold count = 25",
            s2["outer_folds"] == 25,
            f"actual={s2['outer_folds']}",
        )

        add_check(
            checks,
            2,
            "Experiment 3 outer fold count = 18",
            s3["outer_folds"] == 18,
            f"actual={s3['outer_folds']}",
        )

        add_check(
            checks,
            3,
            (
                "Each Experiment 2 participant "
                "is held out exactly once"
            ),
            s2[
                "each_participant_held_out_once"
            ],
            (
                f"participants={s2['participants']}; "
                f"folds={s2['outer_folds']}"
            ),
        )

        add_check(
            checks,
            4,
            (
                "Each Experiment 3 participant "
                "is held out exactly once"
            ),
            s3[
                "each_participant_held_out_once"
            ],
            (
                f"participants={s3['participants']}; "
                f"folds={s3['outer_folds']}"
            ),
        )

        add_check(
            checks,
            5,
            (
                "All Experiment 2 outer folds "
                "preserve complete subject isolation"
            ),
            s2["all_folds_pass"],
            (
                "Every held-out participant is absent "
                "from training; test contains only that "
                "participant; no train/test observation-"
                "key overlap."
            ),
        )

        add_check(
            checks,
            6,
            (
                "All Experiment 3 outer folds "
                "preserve complete subject isolation"
            ),
            s3["all_folds_pass"],
            (
                "Every held-out participant is absent "
                "from training; test contains only that "
                "participant; no train/test observation-"
                "key overlap."
            ),
        )

        add_check(
            checks,
            7,
            (
                "Every Experiment 2 row "
                "is tested exactly once"
            ),
            s2[
                "every_row_tested_exactly_once"
            ],
            (
                "rows_not_tested_exactly_once="
                f"{len(s2['rows_not_tested_exactly_once'])}"
            ),
        )

        add_check(
            checks,
            8,
            (
                "Every Experiment 3 row "
                "is tested exactly once"
            ),
            s3[
                "every_row_tested_exactly_once"
            ],
            (
                "rows_not_tested_exactly_once="
                f"{len(s3['rows_not_tested_exactly_once'])}"
            ),
        )

        folds_df = pd.DataFrame(
            all_fold_records
        )

        exp2_folds = folds_df[
            folds_df["experiment"] == 2
        ]

        exp3_folds = folds_df[
            folds_df["experiment"] == 3
        ]

        exp2_shapes_ok = (
            (exp2_folds["test_rows"] == 10)
            & (exp2_folds["test_attend"] == 5)
            & (exp2_folds["test_distract"] == 5)
        ).all()

        add_check(
            checks,
            9,
            (
                "Experiment 2 test-fold size/class "
                "balance is 10 rows (5/5) "
                "for every participant"
            ),
            bool(exp2_shapes_ok),
            f"folds_checked={len(exp2_folds)}",
        )

        normal_exp3 = exp3_folds[
            exp3_folds[
                "held_out_participant"
            ] != "sub-17"
        ]

        sub17 = exp3_folds[
            exp3_folds[
                "held_out_participant"
            ] == "sub-17"
        ]

        exp3_shapes_ok = (

            (
                (
                    normal_exp3["test_rows"] == 12
                )
                & (
                    normal_exp3["test_attend"] == 6
                )
                & (
                    normal_exp3["test_distract"] == 6
                )
            ).all()

            and len(sub17) == 1

            and int(
                sub17.iloc[0]["test_rows"]
            ) == 10

            and int(
                sub17.iloc[0]["test_attend"]
            ) == 5

            and int(
                sub17.iloc[0]["test_distract"]
            ) == 5
        )

        add_check(
            checks,
            10,
            (
                "Experiment 3 test-fold sizes/class "
                "balance preserve V2 amendment"
            ),
            bool(exp3_shapes_ok),
            (
                "17 participants expected 12 rows "
                "(6/6); sub-17 expected 10 rows (5/5)."
            ),
        )

    gate = (
        "PASS"
        if (
            not technical_errors
            and checks
            and all(
                c["status"] == "PASS"
                for c in checks
            )
        )
        else "FAIL"
    )

    if all_fold_records:

        pd.DataFrame(
            all_fold_records
        ).to_csv(
            outdir / "phase6b_fold_audit.csv",
            index=False,
        )

    if all_assignments:

        pd.DataFrame(
            all_assignments
        ).to_csv(
            outdir / "phase6b_fold_assignments.csv",
            index=False,
        )

    report = {
        "phase":
            "6B — Outer LOSO Structure Verification",

        "model_fitting_performed":
            False,

        "gate":
            gate,

        "inputs": {
            "exp2": str(
                exp2_path.resolve()
            ),
            "exp3": str(
                exp3_path.resolve()
            ),
        },

        "summaries":
            summaries,

        "checks":
            checks,

        "technical_errors":
            technical_errors,
    }

    with open(
        outdir / "phase6b_validation_report.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    text_lines = [
        "PHASE 6B — OUTER LOSO STRUCTURE VERIFICATION",
        "NO MODEL FITTING PERFORMED",
        "=" * 72,
    ]

    for c in checks:

        text_lines.append(
            f"[{c['status']:<10}] "
            f"{c['number']:>2}. "
            f"{c['name']}"
        )

        text_lines.append(
            f"             {c['details']}"
        )

    if technical_errors:

        text_lines.append(
            "TECHNICAL ERRORS:"
        )

        text_lines.extend(
            f"  - {e}"
            for e in technical_errors
        )

    text_lines.extend(
        [
            "=" * 72,
            f"FINAL PHASE 6B GATE: {gate}",
            (
                "Fold audit: "
                f"{outdir / 'phase6b_fold_audit.csv'}"
            ),
            (
                "Fold assignments: "
                f"{outdir / 'phase6b_fold_assignments.csv'}"
            ),
            (
                "Report JSON: "
                f"{outdir / 'phase6b_validation_report.json'}"
            ),
            (
                "Do not continue to Phase 6C "
                "unless the final gate is PASS."
            ),
        ]
    )

    report_txt = (
        "\n".join(text_lines)
        + "\n"
    )

    (
        outdir
        / "phase6b_validation_report.txt"
    ).write_text(
        report_txt,
        encoding="utf-8",
    )

    print(
        report_txt,
        end="",
    )


if __name__ == "__main__":
    main()