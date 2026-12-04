#!/usr/bin/env python3
"""Phase 6A — Input Integrity and Schema Verification

Validates the frozen BBBD Experiment 2/3 V2 feature tables and the Phase 5 V2
scientific freeze manifest. This script performs NO model fitting.

Standard-library only: Python 3.10+ is sufficient.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

EXPECTED = {
    "exp2_sha256": "e9c05aded26efd92b06f4cf4501369860a16042ba0a3413f8f91d67142c7da48",
    "exp3_sha256": "bb311bb7f2372e0a3244847222422c948c634064a5d464d635df4569ab7e34f1",
    "manifest_sha256": "94d21acc379ea5f70e87ac70878768857a882aa2862874d4069074f142f642e3",
    "exp2_rows": 250,
    "exp3_rows": 214,
    "exp2_participants": [
        "sub-01", "sub-02", "sub-03", "sub-05", "sub-06", "sub-07", "sub-09",
        "sub-12", "sub-13", "sub-14", "sub-15", "sub-16", "sub-18", "sub-19",
        "sub-20", "sub-21", "sub-25", "sub-29", "sub-30", "sub-31", "sub-32",
        "sub-33", "sub-34", "sub-35", "sub-36",
    ],
    "exp3_participants": [
        "sub-02", "sub-04", "sub-06", "sub-07", "sub-09", "sub-13", "sub-17",
        "sub-18", "sub-19", "sub-21", "sub-22", "sub-23", "sub-24", "sub-25",
        "sub-26", "sub-27", "sub-29", "sub-31",
    ],
}

EEG_PREDICTORS = [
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
ECG_PREDICTORS = ["mean_hr", "rmssd", "sdnn"]
FUSED_PREDICTORS = EEG_PREDICTORS + ECG_PREDICTORS
METADATA_COLUMNS = [
    "participant_id",
    "experiment",
    "session",
    "condition",
    "trial",
    "window_start_s",
    "window_end_s",
    "common_duration_s",
    "feature_qc_status",
]
EXPECTED_COLUMNS = METADATA_COLUMNS + FUSED_PREDICTORS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"No header row found: {path}")
        return list(reader.fieldnames), list(reader)


def finite_predictor_audit(rows: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    missing: list[dict[str, Any]] = []
    nonfinite: list[dict[str, Any]] = []
    for csv_row_number, row in enumerate(rows, start=2):
        for col in FUSED_PREDICTORS:
            raw = row.get(col)
            if raw is None or raw.strip() == "":
                missing.append({"csv_row": csv_row_number, "column": col, "value": raw})
                continue
            try:
                value = float(raw)
            except ValueError:
                nonfinite.append({"csv_row": csv_row_number, "column": col, "value": raw, "reason": "not numeric"})
                continue
            if not math.isfinite(value):
                nonfinite.append({"csv_row": csv_row_number, "column": col, "value": raw, "reason": "not finite"})
    return missing, nonfinite


def duplicate_keys(rows: list[dict[str, str]], key_cols: tuple[str, ...]) -> list[dict[str, Any]]:
    counts = Counter(tuple(row[c] for c in key_cols) for row in rows)
    return [
        {"key": dict(zip(key_cols, key)), "count": count}
        for key, count in counts.items()
        if count > 1
    ]


def condition_counts(rows: list[dict[str, str]]) -> Counter:
    return Counter(row["condition"] for row in rows)


def participant_audit(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    participants = sorted({row["participant_id"] for row in rows})
    out: dict[str, dict[str, Any]] = {}
    for participant in participants:
        selected = [r for r in rows if r["participant_id"] == participant]
        cc = Counter(r["condition"] for r in selected)
        trials = sorted((r["session"], r["condition"], r["trial"]) for r in selected)
        out[participant] = {
            "rows": len(selected),
            "Attend": cc.get("Attend", 0),
            "Distract": cc.get("Distract", 0),
            "trials": trials,
        }
    return out


def check_120s_windows(rows: list[dict[str, str]], tol: float = 1e-9) -> tuple[bool, float | None]:
    max_error = 0.0
    for row in rows:
        try:
            start = float(row["window_start_s"])
            end = float(row["window_end_s"])
        except (TypeError, ValueError):
            return False, None
        max_error = max(max_error, abs((end - start) - 120.0))
    return max_error <= tol, max_error


def add_check(checks: list[dict[str, Any]], number: int, name: str, status: str, details: str) -> None:
    if status not in {"PASS", "FAIL", "UNRESOLVED"}:
        raise ValueError(status)
    checks.append({"number": number, "name": name, "status": status, "details": details})


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6A frozen-input validation. NO MODEL FITTING.")
    parser.add_argument("--exp2", type=Path, required=True, help="Experiment 2 V2 feature CSV")
    parser.add_argument("--exp3", type=Path, required=True, help="Experiment 3 V2 feature CSV")
    parser.add_argument("--manifest", type=Path, required=True, help="Phase 5 V2 final scientific freeze JSON")
    parser.add_argument("--outdir", type=Path, required=True, help="Output directory for Phase 6A reports")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    technical_errors: list[str] = []

    # Load CSVs.
    try:
        exp2_fields, exp2_rows = read_csv(args.exp2)
        exp3_fields, exp3_rows = read_csv(args.exp3)
    except Exception as exc:
        print(f"FATAL: Could not read input CSVs: {exc}", file=sys.stderr)
        return 2

    # 1-2: exact frozen CSV hashes.
    exp2_hash = sha256_file(args.exp2)
    exp3_hash = sha256_file(args.exp3)
    add_check(checks, 1, "Experiment 2 SHA-256", "PASS" if exp2_hash == EXPECTED["exp2_sha256"] else "FAIL",
              f"actual={exp2_hash}; expected={EXPECTED['exp2_sha256']}")
    add_check(checks, 2, "Experiment 3 SHA-256", "PASS" if exp3_hash == EXPECTED["exp3_sha256"] else "FAIL",
              f"actual={exp3_hash}; expected={EXPECTED['exp3_sha256']}")

    # 3: exact freeze-manifest identity + JSON parseability.
    manifest_hash = None
    manifest_parseable = False
    if not args.manifest.exists():
        add_check(checks, 3, "Freeze manifest consistency", "UNRESOLVED",
                  f"manifest file not found: {args.manifest}")
    else:
        try:
            manifest_hash = sha256_file(args.manifest)
            with args.manifest.open("r", encoding="utf-8-sig") as f:
                json.load(f)
            manifest_parseable = True
        except Exception as exc:
            technical_errors.append(f"Manifest parse error: {exc}")
        manifest_ok = manifest_hash == EXPECTED["manifest_sha256"] and manifest_parseable
        add_check(checks, 3, "Freeze manifest consistency", "PASS" if manifest_ok else "FAIL",
                  f"actual_sha256={manifest_hash}; expected_sha256={EXPECTED['manifest_sha256']}; json_parseable={manifest_parseable}")

    # 4-9: row counts, participants, class balance.
    add_check(checks, 4, "Exp2 row count = 250", "PASS" if len(exp2_rows) == 250 else "FAIL", f"actual={len(exp2_rows)}")
    add_check(checks, 5, "Exp3 row count = 214", "PASS" if len(exp3_rows) == 214 else "FAIL", f"actual={len(exp3_rows)}")

    exp2_participants = sorted({r["participant_id"] for r in exp2_rows})
    exp3_participants = sorted({r["participant_id"] for r in exp3_rows})
    add_check(checks, 6, "Exp2 participant count = 25", "PASS" if len(exp2_participants) == 25 else "FAIL",
              f"actual={len(exp2_participants)}")
    add_check(checks, 7, "Exp3 participant count = 18", "PASS" if len(exp3_participants) == 18 else "FAIL",
              f"actual={len(exp3_participants)}")

    exp2_classes = condition_counts(exp2_rows)
    exp3_classes = condition_counts(exp3_rows)
    add_check(checks, 8, "Exp2 class balance = 125/125", "PASS" if exp2_classes == Counter({"Attend": 125, "Distract": 125}) else "FAIL",
              f"actual={dict(exp2_classes)}")
    add_check(checks, 9, "Exp3 class balance = 107/107", "PASS" if exp3_classes == Counter({"Attend": 107, "Distract": 107}) else "FAIL",
              f"actual={dict(exp3_classes)}")

    # 10-13: frozen predictor schema and dimensions.
    exact_schema = exp2_fields == EXPECTED_COLUMNS and exp3_fields == EXPECTED_COLUMNS
    add_check(checks, 10, "Predictor columns / full schema", "PASS" if exact_schema else "FAIL",
              "Both CSV headers exactly equal frozen metadata + 12 EEG + 3 ECG columns in prespecified order."
              if exact_schema else f"Exp2 columns={exp2_fields}; Exp3 columns={exp3_fields}; expected={EXPECTED_COLUMNS}")
    add_check(checks, 11, "EEG predictor count = 12", "PASS" if len(EEG_PREDICTORS) == 12 and all(c in exp2_fields and c in exp3_fields for c in EEG_PREDICTORS) else "FAIL",
              f"EEG predictors found={sum(c in exp2_fields and c in exp3_fields for c in EEG_PREDICTORS)}")
    add_check(checks, 12, "ECG predictor count = 3", "PASS" if len(ECG_PREDICTORS) == 3 and all(c in exp2_fields and c in exp3_fields for c in ECG_PREDICTORS) else "FAIL",
              f"ECG predictors found={sum(c in exp2_fields and c in exp3_fields for c in ECG_PREDICTORS)}")
    add_check(checks, 13, "Fused predictor count = 15", "PASS" if len(FUSED_PREDICTORS) == 15 and len(set(FUSED_PREDICTORS)) == 15 else "FAIL",
              f"fused_count={len(FUSED_PREDICTORS)}")

    # 14-15: missing/finite predictors.
    exp2_missing, exp2_nonfinite = finite_predictor_audit(exp2_rows)
    exp3_missing, exp3_nonfinite = finite_predictor_audit(exp3_rows)
    add_check(checks, 14, "No missing predictor values", "PASS" if not exp2_missing and not exp3_missing else "FAIL",
              f"Exp2 missing={len(exp2_missing)}; Exp3 missing={len(exp3_missing)}")
    add_check(checks, 15, "All predictors finite", "PASS" if not exp2_nonfinite and not exp3_nonfinite else "FAIL",
              f"Exp2 nonfinite/non-numeric={len(exp2_nonfinite)}; Exp3 nonfinite/non-numeric={len(exp3_nonfinite)}")

    # 16: target labels.
    target_ok = set(exp2_classes) == {"Attend", "Distract"} and set(exp3_classes) == {"Attend", "Distract"}
    add_check(checks, 16, "Target contains only Attend and Distract", "PASS" if target_ok else "FAIL",
              f"Exp2={sorted(exp2_classes)}; Exp3={sorted(exp3_classes)}")

    # 17: subject grouping: exact frozen subject lists and expected rows/conditions per person.
    exp2_pa = participant_audit(exp2_rows)
    exp3_pa = participant_audit(exp3_rows)
    exp2_group_ok = (
        exp2_participants == EXPECTED["exp2_participants"]
        and all(v["rows"] == 10 and v["Attend"] == 5 and v["Distract"] == 5 for v in exp2_pa.values())
        and {r["experiment"] for r in exp2_rows} == {"2"}
        and {(r["session"], r["condition"]) for r in exp2_rows} == {("ses-01", "Attend"), ("ses-02", "Distract")}
    )
    exp3_group_ok = (
        exp3_participants == EXPECTED["exp3_participants"]
        and {r["experiment"] for r in exp3_rows} == {"3"}
        and {(r["session"], r["condition"]) for r in exp3_rows} == {("ses-01", "Attend"), ("ses-02", "Distract")}
    )
    add_check(checks, 17, "Subject grouping is correct", "PASS" if exp2_group_ok and exp3_group_ok else "FAIL",
              f"Exp2 exact subject list/per-person balance={exp2_group_ok}; Exp3 exact subject list/session-condition mapping={exp3_group_ok}")

    # 18: duplicate observation keys. Primary key: experiment + participant + session + trial.
    exp2_dups = duplicate_keys(exp2_rows, ("experiment", "participant_id", "session", "trial"))
    exp3_dups = duplicate_keys(exp3_rows, ("experiment", "participant_id", "session", "trial"))
    add_check(checks, 18, "No duplicate observation keys", "PASS" if not exp2_dups and not exp3_dups else "FAIL",
              f"Exp2 duplicates={len(exp2_dups)}; Exp3 duplicates={len(exp3_dups)}")

    # 19: metadata excluded from the prespecified predictor list; no unexpected columns.
    metadata_overlap = sorted(set(METADATA_COLUMNS) & set(FUSED_PREDICTORS))
    unexpected_exp2 = [c for c in exp2_fields if c not in EXPECTED_COLUMNS]
    unexpected_exp3 = [c for c in exp3_fields if c not in EXPECTED_COLUMNS]
    metadata_ok = not metadata_overlap and not unexpected_exp2 and not unexpected_exp3
    add_check(checks, 19, "Metadata excluded from predictors", "PASS" if metadata_ok else "FAIL",
              f"metadata/predictor overlap={metadata_overlap}; unexpected Exp2 columns={unexpected_exp2}; unexpected Exp3 columns={unexpected_exp3}")

    # 20-22: Experiment 3 amendment.
    sub17_rows = [r for r in exp3_rows if r["participant_id"] == "sub-17"]
    sub17_stim02 = [r for r in sub17_rows if r["trial"] == "Stim-02"]
    add_check(checks, 20, "Exp3 sub-17 / Stim-02 paired exclusion present", "PASS" if len(sub17_stim02) == 0 else "FAIL",
              f"retained sub-17/Stim-02 rows={len(sub17_stim02)}; expected=0")

    sub17_cc = Counter(r["condition"] for r in sub17_rows)
    sub17_ok = len(sub17_rows) == 10 and sub17_cc == Counter({"Attend": 5, "Distract": 5})
    add_check(checks, 21, "sub-17 retained rows = 10 and 5/5", "PASS" if sub17_ok else "FAIL",
              f"rows={len(sub17_rows)}; class_counts={dict(sub17_cc)}")

    other_exp3 = {p: v for p, v in exp3_pa.items() if p != "sub-17"}
    other_ok = len(other_exp3) == 17 and all(v["rows"] == 12 and v["Attend"] == 6 and v["Distract"] == 6 for v in other_exp3.values())
    add_check(checks, 22, "All other Exp3 participants retain expected rows", "PASS" if other_ok else "FAIL",
              f"participants_checked={len(other_exp3)}; expected each=12 rows (6 Attend/6 Distract)")

    # Supplementary non-redesign audits useful for Phase 6A provenance.
    exp2_window_ok, exp2_max_err = check_120s_windows(exp2_rows)
    exp3_window_ok, exp3_max_err = check_120s_windows(exp3_rows)
    supplementary = {
        "feature_qc_status_values": {
            "exp2": sorted({r["feature_qc_status"] for r in exp2_rows}),
            "exp3": sorted({r["feature_qc_status"] for r in exp3_rows}),
        },
        "120_second_window_check": {
            "exp2_pass": exp2_window_ok,
            "exp2_max_abs_error_s": exp2_max_err,
            "exp3_pass": exp3_window_ok,
            "exp3_max_abs_error_s": exp3_max_err,
        },
    }

    if any(c["status"] == "FAIL" for c in checks):
        gate = "FAIL"
    elif any(c["status"] == "UNRESOLVED" for c in checks):
        gate = "UNRESOLVED"
    else:
        gate = "PASS"

    report = {
        "phase": "6A — Input Integrity and Schema Verification",
        "model_fitting_performed": False,
        "gate": gate,
        "inputs": {
            "exp2": str(args.exp2.resolve()),
            "exp3": str(args.exp3.resolve()),
            "manifest": str(args.manifest.resolve()),
        },
        "hashes": {
            "exp2_actual": exp2_hash,
            "exp2_expected": EXPECTED["exp2_sha256"],
            "exp3_actual": exp3_hash,
            "exp3_expected": EXPECTED["exp3_sha256"],
            "manifest_actual": manifest_hash,
            "manifest_expected": EXPECTED["manifest_sha256"],
        },
        "checks": checks,
        "supplementary": supplementary,
        "technical_errors": technical_errors,
    }

    json_path = args.outdir / "phase6a_validation_report.json"
    txt_path = args.outdir / "phase6a_validation_report.txt"
    subject_path = args.outdir / "phase6a_subject_audit.csv"

    with json_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=False)
        f.write("\n")

    with subject_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "participant_id", "rows", "Attend", "Distract"])
        for p in sorted(exp2_pa):
            v = exp2_pa[p]
            writer.writerow([2, p, v["rows"], v["Attend"], v["Distract"]])
        for p in sorted(exp3_pa):
            v = exp3_pa[p]
            writer.writerow([3, p, v["rows"], v["Attend"], v["Distract"]])

    lines = []
    lines.append("PHASE 6A — INPUT INTEGRITY AND SCHEMA VERIFICATION")
    lines.append("NO MODEL FITTING PERFORMED")
    lines.append("=" * 72)
    for c in checks:
        lines.append(f"[{c['status']:<10}] {c['number']:>2}. {c['name']}")
        lines.append(f"             {c['details']}")
    lines.append("=" * 72)
    lines.append(f"FINAL PHASE 6A GATE: {gate}")
    lines.append(f"Report JSON: {json_path}")
    lines.append(f"Subject audit: {subject_path}")
    lines.append("Do not continue to Phase 6B unless the final gate is PASS.")
    with txt_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return 0 if gate == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
