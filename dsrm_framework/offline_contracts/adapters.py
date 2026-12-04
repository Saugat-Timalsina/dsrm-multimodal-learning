"""Read-only, token-preserving imports of the three approved V2 artifacts.

No physiological values are parsed as numbers. Artifact integrity is a local
content check, not an authorship, release, or measurement-validity assertion.
All archival products permit only ``archival_inspect``.
"""
from copy import deepcopy
import csv
import hashlib
import io
import json
from pathlib import Path

from .contracts import ContractError, semantic_hash, thaw, validate, check_global_integrity


V2_MANIFEST_SHA256 = "94d21acc379ea5f70e87ac70878768857a882aa2862874d4069074f142f642e3"
FROZEN_DIRECTORY = Path("Phase6_ML/inputs/frozen")
MANIFEST_NAME = "phase5_v2_final_scientific_freeze.json"
AUDIT_COLUMNS = [
    "participant_id", "experiment", "session", "condition", "trial",
    "window_start_s", "window_end_s", "common_duration_s", "feature_qc_status",
]
EEG_COLUMNS = [
    "eeg_" + band + "_" + region + "_log10_power"
    for band in ("theta", "alpha", "beta")
    for region in ("frontal", "central", "parietal", "occipital")
]
ECG_COLUMNS = ["mean_hr", "rmssd", "sdnn"]
ALL_COLUMNS = AUDIT_COLUMNS + EEG_COLUMNS + ECG_COLUMNS
ARCHIVE_CONFIGURATIONS = {
    "EEG": EEG_COLUMNS,
    "ECG": ECG_COLUMNS,
    "EEG_ECG": EEG_COLUMNS + ECG_COLUMNS,
}


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _read_required(path, locator):
    try:
        return path.read_bytes()
    except (OSError, ValueError) as error:
        raise ContractError("DANGLING_LOCAL_REFERENCE", locator) from error


def _historical_references(manifest):
    """Named upstream references are historical gaps, never local requirements."""
    refs = []

    def add(name, locator, digest):
        refs.append({
            "evidence_id": name,
            "locator": locator,
            "sha256": digest,
            "availability": "unavailable_historical",
            "required_local": False,
            "interpretation": "Not recovered or re-executed by this package",
        })

    qc = manifest["qc"]
    add("independent_qc", qc["independent_qc_path"], qc["independent_qc_sha256"])
    for name in ("feature_extraction_summary", "exclusion_log"):
        add(name, qc[name], qc[name + "_sha256"])
    for name, item in manifest["amendment_records"].items():
        add(name, item["path"], item["sha256"])
    add("eeg_source_audit_summary", manifest["source_audit"]["summary_path"],
        manifest["source_audit"]["summary_sha256"])
    add("superseded_v1_manifest", manifest["supersedes"]["phase5_v1_freeze_manifest"],
        manifest["supersedes"]["phase5_v1_manifest_sha256"])
    return refs


def _verified_tables(workspace_root, expected_manifest_hash):
    check_global_integrity()
    root = Path(workspace_root).resolve()
    manifest_locator = str(FROZEN_DIRECTORY / MANIFEST_NAME)
    raw_manifest = _read_required(root / manifest_locator, "$.source.manifest")
    manifest_hash = _sha256(raw_manifest)
    # The pinned identity cannot be changed by passing an alternative digest.
    if (expected_manifest_hash != V2_MANIFEST_SHA256 or
            manifest_hash != expected_manifest_hash):
        raise ContractError("HASH_MISMATCH", "$.source.manifest.sha256")
    try:
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (UnicodeError, ValueError) as error:
        raise ContractError("SCHEMA_VALUE", "$.source.manifest") from error
    tables = []
    for experiment, expected_rows, expected_participants in ((2, 250, 25), (3, 214, 18)):
        locator = str(FROZEN_DIRECTORY / ("exp%d_features_v2.csv" % experiment))
        raw = _read_required(root / locator, "$.source.locator")
        digest = _sha256(raw)
        declaration = manifest["experiment_%d" % experiment]
        if digest != declaration["feature_table_sha256"]:
            raise ContractError("HASH_MISMATCH", "$.source.sha256")
        try:
            reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
            columns = next(reader)
            rows = list(reader)
        except (UnicodeError, csv.Error, StopIteration) as error:
            raise ContractError("SCHEMA_VALUE", "$.source.csv") from error
        if columns != ALL_COLUMNS:
            raise ContractError("SCHEMA_VALUE", "$.source.columns")
        if any(len(row) != len(columns) for row in rows):
            raise ContractError("LENGTH_MISMATCH", "$.source.rows")
        dictionaries = [dict(zip(columns, row)) for row in rows]
        participants = {row["participant_id"] for row in dictionaries}
        if (len(rows) != expected_rows or len(participants) != expected_participants or
                declaration["rows"] != expected_rows or
                declaration["participants"] != expected_participants):
            raise ContractError("LENGTH_MISMATCH", "$.source.rows")
        keys = [tuple(row[name] for name in (
            "experiment", "participant_id", "session", "trial",
            "window_start_s", "window_end_s")) for row in dictionaries]
        if len(keys) != len(set(keys)):
            raise ContractError("DUPLICATE_KEY", "$.source.rows")
        if any(row["experiment"] != str(experiment) for row in dictionaries):
            raise ContractError("IDENTITY_MISMATCH", "$.source.rows.experiment")
        tables.append({
            "experiment": experiment, "locator": locator, "sha256": digest,
            "rows": rows, "dictionaries": dictionaries,
            "participants": len(participants), "columns": columns,
        })
    return root, manifest, manifest_hash, tables


def _bundle(table, index, configuration, unavailable):
    row = table["dictionaries"][index]
    artifact_id = "V2:exp%d:%s" % (table["experiment"], table["sha256"])
    source = {
        "schema": "SourceRef/1", "artifact_id": artifact_id,
        "source_version": "Phase5_V2", "release": None,
        "sha256": table["sha256"], "locator": table["locator"],
        "adapter_version": "frozen-v2-token-adapter/1",
        "permissions": ["archival_inspect"], "kind": "archive",
    }
    identity = {
        "experiment": row["experiment"], "source_version": "Phase5_V2",
        "artifact_id": artifact_id, "participant": row["participant_id"],
        "session": row["session"], "trial": row["trial"],
        "window": "[" + row["window_start_s"] + "," + row["window_end_s"] + ")",
        "release": None,
    }
    features = ARCHIVE_CONFIGURATIONS[configuration]
    bundle = {
        "schema": "ArchiveBundle/1", "source": source, "identity": identity,
        "configuration": configuration, "feature_names": list(features),
        "feature_tokens": [row[name] for name in features],
        "audit": {name: row[name] for name in AUDIT_COLUMNS},
        "columns": list(table["columns"]), "row_tokens": list(table["rows"][index]),
        "permissions": ["archival_inspect"], "profile": "archival_inspection",
        "purpose": "compatibility_inspection", "upstream_exposure": None,
        "units": None, "physical_accuracy": None, "measurement_validity": None,
        "historical_qc": {
            "feature_qc_status": row["feature_qc_status"],
            "scope": "historical_table_assertion",
            "evidence_ref": artifact_id + "#row-" + str(index + 1),
            "measurement_validity_established": False,
            "v2_manifest_sha256": V2_MANIFEST_SHA256,
            "v2_manifest_locator": str(FROZEN_DIRECTORY / MANIFEST_NAME),
        },
        "unavailable_historical_evidence": deepcopy(unavailable),
    }
    bundle["content_hash"] = semantic_hash(bundle)
    return validate(bundle, "ArchiveBundle")


def read_archive(workspace_root, expected_manifest_hash=V2_MANIFEST_SHA256):
    """Return restricted report/bundles after byte hashes and token checks.

    The only disk reads are the approved manifest and its two frozen tables.
    This function never writes caches, sidecars, or outputs.
    """
    _, manifest, manifest_hash, tables = _verified_tables(
        workspace_root, expected_manifest_hash)
    unavailable = _historical_references(manifest)
    bundles = [
        _bundle(table, index, configuration, unavailable)
        for table in tables for index in range(len(table["rows"]))
        for configuration in ARCHIVE_CONFIGURATIONS
    ]
    # Compare every archived row and feature token against the source view.
    fidelity = True
    cursor = 0
    for table in tables:
        for index, row in enumerate(table["dictionaries"]):
            for configuration, names in ARCHIVE_CONFIGURATIONS.items():
                bundle = bundles[cursor]
                fidelity = fidelity and (
                    thaw(bundle["row_tokens"]) == table["rows"][index] and
                    thaw(bundle["columns"]) == table["columns"] and
                    thaw(bundle["feature_tokens"]) == [row[name] for name in names] and
                    thaw(bundle["feature_names"]) == names and
                    thaw(bundle["audit"]) == {name: row[name] for name in AUDIT_COLUMNS})
                cursor += 1
    if not fidelity:
        raise ContractError("HASH_MISMATCH", "$.archive.token_fidelity")
    report = {
        "rows": [len(table["rows"]) for table in tables],
        "participants": [table["participants"] for table in tables],
        "configurations": [len(names) for names in ARCHIVE_CONFIGURATIONS.values()],
        "bundles": len(bundles), "token_fidelity": fidelity,
        "unresolved_preserved": all(
            bundle["identity"]["release"] is None and
            all(bundle[key] is None for key in (
                "upstream_exposure", "units", "physical_accuracy", "measurement_validity"))
            for bundle in bundles),
        "qc_tokens": sorted({row["feature_qc_status"] for table in tables
                             for row in table["dictionaries"]}),
        "disposition": "RESTRICT", "reasons": ["ARCHIVAL_ONLY"],
        "permissions": ["archival_inspect"],
        "manifest": {"locator": str(FROZEN_DIRECTORY / MANIFEST_NAME),
                     "sha256": manifest_hash, "local_content_integrity": "verified",
                     "authorship_authenticity": None},
        "tables": [{"locator": table["locator"], "sha256": table["sha256"],
                    "rows": len(table["rows"]), "participants": table["participants"],
                    "duplicate_keys": 0, "local_content_integrity": "verified"}
                   for table in tables],
        "unresolved": {"release_crosswalk": None, "device_id": None,
                       "source_device_identity": None, "feature_units": None,
                       "upstream_exposure": None, "physical_timing_accuracy": None,
                       "measurement_validity": None},
        "historical_manifest_qc_assertion": manifest["qc"]["independent_qc_status"],
        "unavailable_historical_evidence": unavailable,
        "analytical_promotion_permitted": False,
        "original_columns": list(ALL_COLUMNS),
    }
    return {"report": report, "bundles": bundles}


def validate_archive_bundle(bundle, workspace_root):
    """Re-import without widening permissions; compare to verified source tokens.

    This rechecks original content, not merely an untrusted embedded hash. A
    renamed profile, altered audit/feature token, invented release, missing gap,
    or widened permission is rejected even if its content hash is recomputed.
    """
    # Work on a new ordinary snapshot; never mutate caller-owned validated data.
    bundle = thaw(bundle)
    if not isinstance(bundle, dict) or not isinstance(bundle.get("source"), dict):
        # Ensure malformed input yields a contract diagnostic, not an attribute error.
        validate(bundle, "ArchiveBundle")
    # Permission failure has a stable locator for attempted analytical promotion.
    if (bundle.get("permissions") != ["archival_inspect"] or
            bundle.get("source", {}).get("permissions") != ["archival_inspect"] or
            bundle.get("profile") != "archival_inspection"):
        raise ContractError("PERMISSION_DENIED", "$.source.permissions")
    validated = validate(bundle, "ArchiveBundle")
    payload = {key: value for key, value in bundle.items() if key != "content_hash"}
    if semantic_hash(payload) != bundle["content_hash"]:
        raise ContractError("HASH_MISMATCH", "$.content_hash")
    _, manifest, _, tables = _verified_tables(workspace_root, V2_MANIFEST_SHA256)
    identity = bundle["identity"]
    unavailable = _historical_references(manifest)
    for table in tables:
        if identity["experiment"] != str(table["experiment"]):
            continue
        for index, row in enumerate(table["dictionaries"]):
            window = "[" + row["window_start_s"] + "," + row["window_end_s"] + ")"
            if (identity["participant"] == row["participant_id"] and
                    identity["session"] == row["session"] and
                    identity["trial"] == row["trial"] and identity["window"] == window):
                expected = _bundle(table, index, bundle["configuration"], unavailable)
                if bundle != thaw(expected):
                    raise ContractError("HASH_MISMATCH", "$.archive.source_tokens")
                return validated
    raise ContractError("IDENTITY_MISMATCH", "$.identity")


def normalize(format_name, raw):
    """Two explicit synthetic source formats -> one immutable ObservationBatch.

    columns: a closed column-oriented ObservationBatch. records: the same closed
    metadata without coordinates/cells/values/claims, plus records containing
    coordinate,cell,value,claims. No repair, inferred claims, or product branches.
    """
    from .contracts import validate_batch, require_synthetic, thaw
    if format_name == 'columns':
        out = validate_batch(raw)
    elif format_name == 'records':
        if not isinstance(raw, dict):
            raise ContractError('SCHEMA_VALUE', '$')
        metadata = set(('schema', 'source', 'identity', 'product', 'modality', 'device_id',
                        'availability', 'origin', 'value_unit', 'time', 'lineage', 'records'))
        for key in metadata:
            if key not in raw:
                raise ContractError('SCHEMA_REQUIRED', '$.' + key)
        for key in raw:
            if key not in metadata:
                raise ContractError('SCHEMA_UNKNOWN', '$.' + key)
        if not isinstance(raw['records'], list):
            raise ContractError('SCHEMA_VALUE', '$.records')
        record = {k: deepcopy(v) for k, v in raw.items() if k != 'records'}
        record.update(coordinates=[], cells=[], values=[], claims=[])
        for i, row in enumerate(raw['records']):
            location = f'$.records[{i}]'
            if not isinstance(row, dict):
                raise ContractError('SCHEMA_VALUE', location)
            if 'claims' not in row:
                raise ContractError('SCHEMA_REQUIRED', location + '.claims')
            if set(row) != {'coordinate','cell','value','claims'}:
                raise ContractError('SCHEMA_VALUE', location)
            claims = row['claims']
            if not isinstance(claims, (list, tuple)):
                raise ContractError('SCHEMA_VALUE', location + '.claims')
            for j, claim in enumerate(claims):
                validate(claim, 'Claim', locator=f'{location}.claims[{j}]')
            record['coordinates'].append(row['coordinate'])
            record['cells'].append(deepcopy(row['cell']))
            record['values'].append(row['value'])
            record['claims'].extend(thaw(claims))
        out = validate_batch(record)
    else:
        raise ContractError('UNSUPPORTED_FORMAT', '$.format')
    require_synthetic(out, 'mean')
    return out
