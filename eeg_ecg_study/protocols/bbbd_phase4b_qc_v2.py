#!/usr/bin/env python3
"""
BBBD Phase 4B participant-level signal QC — v2
-----------------------------------------
Reads the ACTUAL extracted BBBD Experiment 2 / Experiment 3 folders locally.
It does NOT engineer features, segment windows, or train models.

Outputs per experiment:
  - expX_trial_qc.csv
  - expX_participant_qc.csv
  - expX_summary.json
  - expX_file_manifest.csv

Evidence labels used:
  VERIFIED FROM FILE
  UNRESOLVED
  DECISION

Recommended:
  python -m pip install pandas numpy mne

Example:
  python bbbd_phase4b_qc_v2.py --exp2 "/path/to/experiment2" --exp3 "/path/to/experiment3" --outdir "./phase4b_qc"
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import mne
except Exception:
    mne = None

LABEL_VERIFIED = "VERIFIED FROM FILE"
LABEL_UNRESOLVED = "UNRESOLVED"
LABEL_DECISION = "DECISION"

SESSION_MAP = {
    "ses-01": "Attend",
    "ses-02": "Distract",
}
EXPECTED_TRIALS = {2: 5, 3: 6}
EXPECTED_EEG_CHANNELS = 64

# Cross-modal duration differences are REPORTED, not automatically used to exclude.
# This avoids inventing an arbitrary synchronization threshold.
DURATION_WARNING_SECONDS = 5.0

@dataclass
class IndexedFile:
    path: Path
    lower_name: str
    rel: str

def safe_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def read_participants(root: Path) -> List[str]:
    p = root / "participants.tsv"
    if not p.exists():
        raise FileNotFoundError(f"participants.tsv not found at {p}")
    df = pd.read_csv(p, sep="\t", dtype=str)
    if "participant_id" not in df.columns:
        raise ValueError(f"participant_id column missing from {p}")
    ids = [str(x).strip() for x in df["participant_id"].dropna().tolist()]
    if not ids:
        raise ValueError(f"No participants found in {p}")
    return ids

def detect_experiment(root: Path, explicit: Optional[int]) -> int:
    if explicit in (2, 3):
        return explicit
    meta = safe_json(root / "dataset_description.json")
    name = str(meta.get("Name", ""))
    m = re.search(r"Experiment\s*([23])", name, flags=re.I)
    if m:
        return int(m.group(1))
    raise ValueError(
        "Could not determine experiment number from dataset_description.json. "
        "Pass --experiment 2 or --experiment 3."
    )

def build_index(root: Path) -> List[IndexedFile]:
    out: List[IndexedFile] = []
    for dirpath, _, filenames in os.walk(root):
        d = Path(dirpath)
        for name in filenames:
            p = d / name
            try:
                rel = str(p.relative_to(root))
            except Exception:
                rel = str(p)
            out.append(IndexedFile(p, name.lower(), rel.replace("\\", "/")))
    return out

def normalize_trial_tokens(trial_num: int) -> List[str]:
    # Match common BIDS forms: stim01, stim-01, Stim-01, task-stim01, etc.
    nn = f"{trial_num:02d}"
    return [f"stim{nn}", f"stim-{nn}", f"stim_{nn}"]

def belongs_to(indexed: IndexedFile, pid: str, ses: str, trial_num: int) -> bool:
    rel = indexed.rel.lower()
    if pid.lower() not in rel or ses.lower() not in rel:
        return False
    return any(tok in rel for tok in normalize_trial_tokens(trial_num))

def pick_candidates(
    index: Sequence[IndexedFile],
    pid: str,
    ses: str,
    trial_num: int,
    kind: str,
) -> List[Path]:
    candidates: List[Tuple[int, str, Path]] = []
    for f in index:
        if not belongs_to(f, pid, ses, trial_num):
            continue
        rel = f.rel.lower()
        name = f.lower_name

        score = 0
        ok = False

        if kind == "eeg":
            ok = name.endswith(".bdf") and "/eeg/" in f"/{rel}"
            if ok:
                if rel.startswith("derivatives/") or "/derivatives/" in f"/{rel}":
                    score += 100
                if "desc-" in name or "filtered" in name or "preproc" in name:
                    score += 20
                if "event" in name:
                    ok = False

        elif kind == "ecg":
            ok = (name.endswith(".tsv.gz") or name.endswith(".tsv")) and "/beh/" in f"/{rel}"
            if ok and ("ecg" in name):
                if "heartrate" in name or "heart_rate" in name or "rpeak" in name or "r-peak" in name:
                    ok = False
                if ok:
                    if rel.startswith("derivatives/") or "/derivatives/" in f"/{rel}":
                        score += 100
                    if "filtered" in name or "desc-" in name:
                        score += 20

        elif kind == "hr":
            ok = (name.endswith(".tsv.gz") or name.endswith(".tsv")) and "/beh/" in f"/{rel}"
            if ok:
                ok = any(k in name for k in ("heartrate", "heart_rate", "heart-rate"))
                if ok and (rel.startswith("derivatives/") or "/derivatives/" in f"/{rel}"):
                    score += 100

        elif kind == "rpeak":
            ok = (name.endswith(".tsv.gz") or name.endswith(".tsv")) and "/beh/" in f"/{rel}"
            if ok:
                ok = any(k in name for k in ("rpeak", "r-peak", "r_peak"))
                if ok and (rel.startswith("derivatives/") or "/derivatives/" in f"/{rel}"):
                    score += 100

        if ok:
            candidates.append((-score, rel, f.path))

    candidates.sort()
    return [p for _, _, p in candidates]

def sidecar_for(path: Path) -> Optional[Path]:
    name = path.name
    if name.endswith(".tsv.gz"):
        base = name[:-7]
    elif name.endswith(".tsv"):
        base = name[:-4]
    elif name.endswith(".bdf"):
        base = name[:-4]
    else:
        base = path.stem
    p = path.with_name(base + ".json")
    return p if p.exists() else None

def sampling_frequency_from_sidecar(path: Path) -> Optional[float]:
    side = sidecar_for(path)
    if not side:
        return None
    d = safe_json(side)
    for key in ("SamplingFrequency", "sampling_frequency", "SamplingRate", "sampling_rate"):
        if key in d:
            try:
                return float(d[key])
            except Exception:
                pass
    return None

def read_tabular(path: Path) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    try:
        df = pd.read_csv(path, sep="\t", compression="infer")
        return df, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

def numeric_summary(df: pd.DataFrame) -> dict:
    if df is None:
        return {}
    numeric = df.select_dtypes(include=[np.number])
    # If dtype inference left numbers as strings, try coercion column by column.
    if numeric.shape[1] == 0 and df.shape[1] > 0:
        converted = {}
        for c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            if s.notna().sum() > 0:
                converted[c] = s
        numeric = pd.DataFrame(converted)

    if numeric.shape[1] == 0:
        return {
            "numeric_columns": 0,
            "numeric_values": 0,
            "finite_values": 0,
            "nonfinite_values": 0,
            "all_numeric_missing": True,
        }

    arr = numeric.to_numpy(dtype=float, copy=False)
    total = int(arr.size)
    finite_mask = np.isfinite(arr)
    finite = int(finite_mask.sum())
    nonfinite = total - finite
    return {
        "numeric_columns": int(numeric.shape[1]),
        "numeric_values": total,
        "finite_values": finite,
        "nonfinite_values": nonfinite,
        "all_numeric_missing": finite == 0,
    }

def first_numeric_series(df: pd.DataFrame) -> Optional[pd.Series]:
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() > 0:
            return s.dropna()
    return None

def infer_duration_from_table(path: Path, df: pd.DataFrame) -> Tuple[Optional[float], str]:
    # Prefer explicit time/timestamp columns.
    for c in df.columns:
        cl = str(c).lower()
        if any(k in cl for k in ("time", "timestamp", "onset")):
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(s) >= 2:
                dur = float(s.max() - s.min())
                if math.isfinite(dur) and dur >= 0:
                    return dur, f"derived from column {c}"
    sf = sampling_frequency_from_sidecar(path)
    if sf and sf > 0 and len(df) > 0:
        return float(len(df) / sf), f"derived from rows / sidecar SamplingFrequency={sf}"
    return None, "duration unavailable from file/sidecar"

def qc_eeg(path: Optional[Path]) -> dict:
    out = {
        "eeg_path": str(path) if path else "",
        "eeg_exists": bool(path and path.exists()),
        "eeg_opens": False,
        "eeg_n_channels": None,
        "eeg_n_eeg_channels": None,
        "eeg_sfreq_hz": None,
        "eeg_duration_s": None,
        "eeg_nonfinite_values": None,
        "eeg_flat_channel_count": None,
        "eeg_status": LABEL_UNRESOLVED,
        "eeg_reason": "",
    }
    if not path:
        out["eeg_status"] = LABEL_VERIFIED
        out["eeg_reason"] = "No EEG candidate found in full extracted experiment tree for this participant/session/trial."
        return out
    if not path.exists():
        out["eeg_status"] = LABEL_VERIFIED
        out["eeg_reason"] = f"Indexed EEG path no longer exists: {path}"
        return out
    if path.stat().st_size == 0:
        out["eeg_status"] = LABEL_VERIFIED
        out["eeg_reason"] = "EEG BDF exists but is 0 bytes."
        return out
    if mne is None:
        out["eeg_status"] = LABEL_UNRESOLVED
        out["eeg_reason"] = "mne is not installed, so BDF readability/header QC could not be performed."
        return out
    try:
        raw = mne.io.read_raw_bdf(str(path), preload=False, verbose="ERROR")
        out["eeg_opens"] = True
        out["eeg_n_channels"] = int(len(raw.ch_names))
        try:
            types = raw.get_channel_types()
            out["eeg_n_eeg_channels"] = int(sum(t == "eeg" for t in types))
        except Exception:
            out["eeg_n_eeg_channels"] = None
        out["eeg_sfreq_hz"] = float(raw.info["sfreq"])
        out["eeg_duration_s"] = float(raw.n_times / raw.info["sfreq"]) if raw.info["sfreq"] else None

        # Read the actual EEG samples (one file at a time) to catch obvious
        # all-NaN/Inf or completely flat channels. This is QC, not feature engineering.
        data = raw.get_data()
        out["eeg_nonfinite_values"] = int(np.size(data) - np.isfinite(data).sum())
        finite_for_ptp = np.where(np.isfinite(data), data, np.nan)
        ptp = np.nanmax(finite_for_ptp, axis=1) - np.nanmin(finite_for_ptp, axis=1)
        out["eeg_flat_channel_count"] = int(np.sum(np.isfinite(ptp) & (ptp == 0)))
        del data, finite_for_ptp, ptp

        # Evidence-based hard checks only.
        actual_eeg = out["eeg_n_eeg_channels"]
        actual_total = out["eeg_n_channels"]
        channel_ok = (
            (actual_eeg is not None and actual_eeg >= EXPECTED_EEG_CHANNELS)
            or (actual_eeg in (None, 0) and actual_total is not None and actual_total >= EXPECTED_EEG_CHANNELS)
        )
        duration_ok = out["eeg_duration_s"] is not None and out["eeg_duration_s"] > 0
        sfreq_ok = out["eeg_sfreq_hz"] is not None and out["eeg_sfreq_hz"] > 0

        if not channel_ok:
            out["eeg_status"] = LABEL_VERIFIED
            out["eeg_reason"] = (
                f"BDF opens, but channel count is below expected {EXPECTED_EEG_CHANNELS}: "
                f"total={actual_total}, typed_EEG={actual_eeg}."
            )
        elif not duration_ok or not sfreq_ok:
            out["eeg_status"] = LABEL_VERIFIED
            out["eeg_reason"] = (
                f"BDF opens but has invalid duration/sampling frequency: "
                f"duration={out['eeg_duration_s']}, sfreq={out['eeg_sfreq_hz']}."
            )
        elif out["eeg_nonfinite_values"] and out["eeg_nonfinite_values"] > 0:
            out["eeg_status"] = LABEL_VERIFIED
            out["eeg_reason"] = (
                f"BDF opens but actual samples contain {out['eeg_nonfinite_values']} non-finite values."
            )
        elif out["eeg_flat_channel_count"] and out["eeg_flat_channel_count"] > 0:
            out["eeg_status"] = LABEL_UNRESOLVED
            out["eeg_reason"] = (
                f"BDF opens with expected header, but {out['eeg_flat_channel_count']} channel(s) are completely flat; "
                "review before participant-level exclusion."
            )
        else:
            out["eeg_status"] = LABEL_VERIFIED
            out["eeg_reason"] = (
                f"BDF opens and samples read; total channels={actual_total}, typed EEG channels={actual_eeg}, "
                f"sfreq={out['eeg_sfreq_hz']:.6g} Hz, duration={out['eeg_duration_s']:.3f} s, "
                f"non-finite samples={out['eeg_nonfinite_values']}, flat channels={out['eeg_flat_channel_count']}."
            )
    except Exception as e:
        out["eeg_status"] = LABEL_VERIFIED
        out["eeg_reason"] = f"EEG BDF exists but failed to open: {type(e).__name__}: {e}"
    return out

def qc_table_file(path: Optional[Path], label: str) -> dict:
    prefix = label.lower()
    out = {
        f"{prefix}_path": str(path) if path else "",
        f"{prefix}_exists": bool(path and path.exists()),
        f"{prefix}_opens": False,
        f"{prefix}_rows": None,
        f"{prefix}_numeric_columns": None,
        f"{prefix}_nonfinite_values": None,
        f"{prefix}_duration_s": None,
        f"{prefix}_duration_source": "",
        f"{prefix}_status": LABEL_UNRESOLVED,
        f"{prefix}_reason": "",
    }
    if not path:
        out[f"{prefix}_status"] = LABEL_VERIFIED
        out[f"{prefix}_reason"] = f"No {label} candidate found in full extracted experiment tree for this participant/session/trial."
        return out
    if not path.exists():
        out[f"{prefix}_status"] = LABEL_VERIFIED
        out[f"{prefix}_reason"] = f"Indexed {label} path no longer exists: {path}"
        return out
    if path.stat().st_size == 0:
        out[f"{prefix}_status"] = LABEL_VERIFIED
        out[f"{prefix}_reason"] = f"{label} file exists but is 0 bytes."
        return out

    df, err = read_tabular(path)
    if err:
        out[f"{prefix}_status"] = LABEL_VERIFIED
        out[f"{prefix}_reason"] = f"{label} file exists but failed to open: {err}"
        return out

    out[f"{prefix}_opens"] = True
    out[f"{prefix}_rows"] = int(len(df))
    sm = numeric_summary(df)
    out[f"{prefix}_numeric_columns"] = sm.get("numeric_columns")
    out[f"{prefix}_nonfinite_values"] = sm.get("nonfinite_values")
    dur, dur_src = infer_duration_from_table(path, df)
    out[f"{prefix}_duration_s"] = dur
    out[f"{prefix}_duration_source"] = dur_src

    if len(df) == 0:
        out[f"{prefix}_status"] = LABEL_VERIFIED
        out[f"{prefix}_reason"] = f"{label} file opens but has 0 data rows."
    elif sm.get("numeric_columns", 0) == 0:
        out[f"{prefix}_status"] = LABEL_VERIFIED
        out[f"{prefix}_reason"] = f"{label} file opens but has no readable numeric columns."
    elif sm.get("all_numeric_missing"):
        out[f"{prefix}_status"] = LABEL_VERIFIED
        out[f"{prefix}_reason"] = f"{label} file opens but all numeric values are missing/non-finite."
    else:
        out[f"{prefix}_status"] = LABEL_VERIFIED
        out[f"{prefix}_reason"] = (
            f"{label} file opens; rows={len(df)}, numeric columns={sm.get('numeric_columns')}, "
            f"non-finite numeric values={sm.get('nonfinite_values')}; {dur_src}"
            + (f", duration={dur:.3f} s." if dur is not None else ".")
        )
    return out

def qc_hr(path: Optional[Path]) -> dict:
    out = qc_table_file(path, "HR")
    if not path or not out["hr_opens"]:
        out["hr_min"] = None
        out["hr_max"] = None
        out["hr_nonpositive_count"] = None
        out["hr_outside_20_250_count"] = None
        return out
    df, _ = read_tabular(path)
    s = first_numeric_series(df) if df is not None else None
    if s is None or len(s) == 0:
        out["hr_min"] = None
        out["hr_max"] = None
        out["hr_nonpositive_count"] = None
        out["hr_outside_20_250_count"] = None
        return out
    vals = s.to_numpy(float)
    finite = vals[np.isfinite(vals)]
    out["hr_min"] = float(np.min(finite)) if len(finite) else None
    out["hr_max"] = float(np.max(finite)) if len(finite) else None
    out["hr_nonpositive_count"] = int(np.sum(finite <= 0)) if len(finite) else 0
    out["hr_outside_20_250_count"] = int(np.sum((finite < 20) | (finite > 250))) if len(finite) else 0
    if out["hr_nonpositive_count"] and out["hr_nonpositive_count"] > 0:
        out["hr_reason"] += f" VERIFIED issue: {out['hr_nonpositive_count']} non-positive HR values."
    elif out["hr_outside_20_250_count"] and out["hr_outside_20_250_count"] > 0:
        out["hr_reason"] += (
            f" Warning only: {out['hr_outside_20_250_count']} HR values fall outside 20–250 bpm; "
            "this is reported for review and is not an automatic exclusion."
        )
    return out

def qc_rpeak(path: Optional[Path]) -> dict:
    out = qc_table_file(path, "RPEAK")
    out.update({
        "rpeak_count": None,
        "rpeak_first_s": None,
        "rpeak_last_s": None,
        "rpeak_monotonic_increasing": None,
        "rpeak_nonpositive_intervals": None,
    })
    if not path or not out["rpeak_opens"]:
        return out
    df, _ = read_tabular(path)
    s = first_numeric_series(df) if df is not None else None
    if s is None or len(s) == 0:
        return out
    vals = s.to_numpy(float)
    vals = vals[np.isfinite(vals)]
    out["rpeak_count"] = int(len(vals))
    if len(vals):
        out["rpeak_first_s"] = float(vals[0])
        out["rpeak_last_s"] = float(vals[-1])
    if len(vals) >= 2:
        diffs = np.diff(vals)
        out["rpeak_monotonic_increasing"] = bool(np.all(diffs > 0))
        out["rpeak_nonpositive_intervals"] = int(np.sum(diffs <= 0))
        if out["rpeak_nonpositive_intervals"] > 0:
            out["rpeak_reason"] += (
                f" VERIFIED issue: {out['rpeak_nonpositive_intervals']} non-positive consecutive R-peak intervals."
            )
    else:
        out["rpeak_monotonic_increasing"] = False
        out["rpeak_nonpositive_intervals"] = None
        out["rpeak_reason"] += " VERIFIED issue: fewer than 2 finite R-peak timestamps."
    return out

def hard_failure_reason(row: dict) -> List[str]:
    failures: List[str] = []

    # EEG
    if not row.get("eeg_path"):
        failures.append("EEG file missing")
    elif not row.get("eeg_opens"):
        failures.append("EEG file unreadable")
    else:
        typed = row.get("eeg_n_eeg_channels")
        total = row.get("eeg_n_channels")
        channel_ok = (
            (typed is not None and typed >= EXPECTED_EEG_CHANNELS)
            or (typed in (None, 0) and total is not None and total >= EXPECTED_EEG_CHANNELS)
        )
        if not channel_ok:
            failures.append(f"EEG channel count below expected {EXPECTED_EEG_CHANNELS}")
        if row.get("eeg_duration_s") is None or row.get("eeg_duration_s") <= 0:
            failures.append("EEG duration invalid")
        if row.get("eeg_nonfinite_values") not in (None, 0):
            failures.append("EEG contains non-finite sample values")

    # ECG / HR / R-peak
    for prefix, pretty in (("ecg", "ECG"), ("hr", "HR"), ("rpeak", "R-peak")):
        if not row.get(f"{prefix}_path"):
            failures.append(f"{pretty} file missing")
        elif not row.get(f"{prefix}_opens"):
            failures.append(f"{pretty} file unreadable")
        elif row.get(f"{prefix}_rows") in (None, 0):
            failures.append(f"{pretty} file empty")
        elif row.get(f"{prefix}_numeric_columns") in (None, 0):
            failures.append(f"{pretty} has no numeric data")
        else:
            total_numeric = row.get(f"{prefix}_rows", 0) * row.get(f"{prefix}_numeric_columns", 0)
            nonfinite = row.get(f"{prefix}_nonfinite_values")
            if nonfinite is not None and total_numeric > 0 and nonfinite >= total_numeric:
                failures.append(f"{pretty} contains no finite numeric signal values")

    if row.get("hr_nonpositive_count") not in (None, 0):
        failures.append("HR contains non-positive values")
    if row.get("rpeak_count") is not None and row.get("rpeak_count") < 2:
        failures.append("R-peak file has fewer than 2 finite timestamps")
    if row.get("rpeak_monotonic_increasing") is False:
        failures.append("R-peak timestamps are not strictly increasing")

    return failures

def unresolved_reason(row: dict) -> List[str]:
    reasons: List[str] = []
    # Raw and derivative versions may both exist. Candidate multiplicity alone is
    # not an ambiguity because candidate selection deterministically prefers derivatives.
    # Cross-modal duration mismatch is flagged, not auto-excluded.
    ed = row.get("eeg_duration_s")
    cd = row.get("ecg_duration_s")
    if ed is not None and cd is not None and abs(ed - cd) > DURATION_WARNING_SECONDS:
        reasons.append(
            f"EEG vs ECG duration differs by {abs(ed-cd):.3f} s "
            f"(EEG={ed:.3f}, ECG={cd:.3f})"
        )

    if row.get("eeg_flat_channel_count") not in (None, 0):
        reasons.append(f"{int(row['eeg_flat_channel_count'])} completely flat EEG channel(s)")

    # Check whether R-peaks extend beyond known signal duration.
    rlast = row.get("rpeak_last_s")
    if rlast is not None:
        known_durations = [x for x in (ed, cd) if x is not None and x >= 0]
        if known_durations:
            max_d = max(known_durations)
            if rlast > max_d + DURATION_WARNING_SECONDS:
                reasons.append(
                    f"last R-peak timestamp {rlast:.3f}s exceeds known signal duration "
                    f"{max_d:.3f}s by >{DURATION_WARNING_SECONDS:.1f}s"
                )
    return reasons

def qc_experiment(root: Path, experiment: int, outdir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    root = root.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    participants = read_participants(root)
    index = build_index(root)
    ntrials = EXPECTED_TRIALS[experiment]

    manifest = pd.DataFrame({
        "relative_path": [f.rel for f in index],
        "size_bytes": [f.path.stat().st_size if f.path.exists() else None for f in index],
    })
    manifest.to_csv(outdir / f"exp{experiment}_file_manifest.csv", index=False)

    rows: List[dict] = []
    for pid in participants:
        for ses, condition in SESSION_MAP.items():
            for trial_num in range(1, ntrials + 1):
                base = {
                    "evidence_label": LABEL_VERIFIED,
                    "participant_id": pid,
                    "experiment": experiment,
                    "session": ses,
                    "condition": condition,
                    "trial": f"Stim-{trial_num:02d}",
                }

                cands = {
                    k: pick_candidates(index, pid, ses, trial_num, k)
                    for k in ("eeg", "ecg", "hr", "rpeak")
                }
                for k, paths in cands.items():
                    base[f"{k}_candidate_count"] = len(paths)
                    base[f"{k}_all_candidates"] = " | ".join(str(p) for p in paths)

                eeg = qc_eeg(cands["eeg"][0] if cands["eeg"] else None)
                ecg = qc_table_file(cands["ecg"][0] if cands["ecg"] else None, "ECG")
                hr = qc_hr(cands["hr"][0] if cands["hr"] else None)
                rp = qc_rpeak(cands["rpeak"][0] if cands["rpeak"] else None)

                row = {**base, **eeg, **ecg, **hr, **rp}

                failures = hard_failure_reason(row)
                unresolved = unresolved_reason(row)

                # Decision is separated from observed facts.
                if failures:
                    row["decision_label"] = LABEL_DECISION
                    row["include_exclude_decision"] = "EXCLUDE TRIAL"
                    row["decision_reason"] = "; ".join(failures)
                elif unresolved:
                    row["decision_label"] = LABEL_DECISION
                    row["include_exclude_decision"] = "UNRESOLVED"
                    row["decision_reason"] = "; ".join(unresolved)
                else:
                    row["decision_label"] = LABEL_DECISION
                    row["include_exclude_decision"] = "INCLUDE TRIAL"
                    row["decision_reason"] = (
                        "All four required file types were found and opened; EEG has expected channel count "
                        "and positive duration; ECG/HR/R-peak tables are nonempty and numeric; "
                        "R-peak timestamps pass basic ordering checks."
                    )
                rows.append(row)

    trial_df = pd.DataFrame(rows)
    trial_path = outdir / f"exp{experiment}_trial_qc.csv"
    trial_df.to_csv(trial_path, index=False)

    # Participant-level summary. We report strict complete-case eligibility,
    # but do not silently enforce it as the only possible analysis rule.
    p_rows = []
    expected_rows = ntrials * 2
    for pid, g in trial_df.groupby("participant_id", sort=False):
        include_n = int((g["include_exclude_decision"] == "INCLUDE TRIAL").sum())
        exclude_n = int((g["include_exclude_decision"] == "EXCLUDE TRIAL").sum())
        unresolved_n = int((g["include_exclude_decision"] == "UNRESOLVED").sum())
        attend_included = int(((g["condition"] == "Attend") & (g["include_exclude_decision"] == "INCLUDE TRIAL")).sum())
        distract_included = int(((g["condition"] == "Distract") & (g["include_exclude_decision"] == "INCLUDE TRIAL")).sum())

        if exclude_n > 0:
            strict = "EXCLUDE FROM STRICT COMPLETE MATCHED COHORT"
            reason = "At least one required participant×condition×trial row has a verified hard failure."
        elif unresolved_n > 0:
            strict = "UNRESOLVED"
            reason = "No hard failure found, but at least one trial has an unresolved QC warning."
        elif include_n == expected_rows:
            strict = "ELIGIBLE FOR STRICT COMPLETE MATCHED COHORT"
            reason = "All expected trials in both conditions passed basic file/readability QC."
        else:
            strict = "UNRESOLVED"
            reason = "Unexpected row count/status combination; review trial table."

        p_rows.append({
            "evidence_label": LABEL_VERIFIED,
            "decision_label": LABEL_DECISION,
            "participant_id": pid,
            "experiment": experiment,
            "expected_trial_rows": expected_rows,
            "included_trial_rows": include_n,
            "excluded_trial_rows": exclude_n,
            "unresolved_trial_rows": unresolved_n,
            "attend_included_trials": attend_included,
            "distract_included_trials": distract_included,
            "strict_complete_case_decision": strict,
            "decision_reason": reason,
            "verified_trial_failure_reasons": " | ".join(
                sorted(set(g.loc[g["include_exclude_decision"] == "EXCLUDE TRIAL", "decision_reason"].astype(str)))
            ),
            "unresolved_trial_reasons": " | ".join(
                sorted(set(g.loc[g["include_exclude_decision"] == "UNRESOLVED", "decision_reason"].astype(str)))
            ),
        })

    participant_df = pd.DataFrame(p_rows)
    participant_df.to_csv(outdir / f"exp{experiment}_participant_qc.csv", index=False)

    strict_eligible = participant_df["strict_complete_case_decision"].eq(
        "ELIGIBLE FOR STRICT COMPLETE MATCHED COHORT"
    )
    strict_excluded = participant_df["strict_complete_case_decision"].eq(
        "EXCLUDE FROM STRICT COMPLETE MATCHED COHORT"
    )
    strict_unresolved = participant_df["strict_complete_case_decision"].eq("UNRESOLVED")

    summary = {
        "evidence_label": LABEL_VERIFIED,
        "decision_label": LABEL_DECISION,
        "experiment": experiment,
        "experiment_root": str(root),
        "participants_in_participants_tsv": len(participants),
        "expected_trials_per_participant": expected_rows,
        "expected_total_trial_rows": len(participants) * expected_rows,
        "actual_qc_rows": len(trial_df),
        "trial_include_count": int((trial_df["include_exclude_decision"] == "INCLUDE TRIAL").sum()),
        "trial_exclude_count": int((trial_df["include_exclude_decision"] == "EXCLUDE TRIAL").sum()),
        "trial_unresolved_count": int((trial_df["include_exclude_decision"] == "UNRESOLVED").sum()),
        "strict_complete_matched_eligible_n": int(strict_eligible.sum()),
        "strict_complete_matched_excluded_n": int(strict_excluded.sum()),
        "strict_complete_matched_unresolved_n": int(strict_unresolved.sum()),
        "strict_complete_matched_eligible_participants": participant_df.loc[
            strict_eligible, "participant_id"
        ].tolist(),
        "strict_complete_matched_excluded_participants": participant_df.loc[
            strict_excluded, "participant_id"
        ].tolist(),
        "strict_complete_matched_unresolved_participants": participant_df.loc[
            strict_unresolved, "participant_id"
        ].tolist(),
        "important_note": (
            "The strict complete-case matched cohort is a DECISION rule requiring every expected Attend and "
            "Distract trial to pass EEG+ECG+HR+R-peak basic QC. The raw QC tables preserve trial-level evidence "
            "so a different pre-specified cohort rule can be evaluated without re-reading the signals."
        ),
    }
    with (outdir / f"exp{experiment}_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return trial_df, participant_df, summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp2", type=Path, help="Path to extracted Experiment 2 root")
    ap.add_argument("--exp3", type=Path, help="Path to extracted Experiment 3 root")
    ap.add_argument("--experiment", type=int, choices=[2, 3], help="Use with --root")
    ap.add_argument("--root", type=Path, help="Single experiment root")
    ap.add_argument("--outdir", type=Path, default=Path("phase4b_qc_output"))
    args = ap.parse_args()

    jobs: List[Tuple[Path, int]] = []
    if args.exp2:
        jobs.append((args.exp2, 2))
    if args.exp3:
        jobs.append((args.exp3, 3))
    if args.root:
        exp = detect_experiment(args.root, args.experiment)
        jobs.append((args.root, exp))

    if not jobs:
        ap.error("Provide --exp2, --exp3, or --root.")

    if mne is None:
        print(
            "WARNING: mne is not installed. BDF header/readability QC will remain UNRESOLVED.\n"
            "Install it with: python -m pip install mne pandas numpy",
            file=sys.stderr,
        )

    all_summaries = []
    for root, exp in jobs:
        if not root.exists():
            raise FileNotFoundError(root)
        exp_out = args.outdir / f"experiment{exp}"
        print(f"QC Experiment {exp}: {root}")
        trial_df, participant_df, summary = qc_experiment(root, exp, exp_out)
        all_summaries.append(summary)
        print(
            f"Experiment {exp}: participants={summary['participants_in_participants_tsv']}, "
            f"strict eligible={summary['strict_complete_matched_eligible_n']}, "
            f"strict excluded={summary['strict_complete_matched_excluded_n']}, "
            f"unresolved={summary['strict_complete_matched_unresolved_n']}"
        )

    args.outdir.mkdir(parents=True, exist_ok=True)
    with (args.outdir / "phase4b_combined_summary.json").open("w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)

    print(f"\nQC outputs written to: {args.outdir.resolve()}")

if __name__ == "__main__":
    main()
