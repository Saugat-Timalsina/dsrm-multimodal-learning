"""M1: closed schema validation, immutable snapshots, canonical content hashes.

validate(record, type_name) always returns a new, recursively immutable snapshot.
No caller-owned object is mutated. Nullable evidence is distinct from absence.
"""
from pathlib import Path
from types import MappingProxyType
from collections.abc import Mapping
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
import re

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SPEC_SEAL_SHA256 = '5553282d9e86a0c65e81fbf06932655a8954e9d28c299e5e37302585302a1c6e'
SCHEMA_FILE = 'spec/schemas_v2.json'
POLICY_FILE = 'spec/policy_v3.json'
REGISTRY_FILE = 'spec/reference_registry_v3.json'

class ContractError(Exception):
    def __init__(self, reason, locator='', disposition='REJECT'):
        self.reason, self.locator, self.disposition = reason, locator, disposition
        super().__init__(reason + (' at ' + locator if locator else ''))

def thaw(value):
    if isinstance(value, Mapping):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw(v) for v in value]
    return value

def freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    return value

def canonical_bytes(value):
    try:
        return json.dumps(thaw(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    except (ValueError, TypeError):
        raise ContractError('NONCANONICAL_CONTENT', '$')

def semantic_hash(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def sealed_content(record):
    return semantic_hash({k: v for k, v in record.items() if k != 'content_hash'})


def _read_seal_artifact(root, relative, locator):
    """Read once, preserving the distinction between unavailable and invalid evidence."""
    name = Path(relative)
    if name.is_absolute() or '..' in name.parts:
        raise ContractError('GLOBAL_MANIFEST_INTEGRITY', locator)
    path = Path(root)
    try:
        for part in name.parts:
            path = path / part
            if path.is_symlink():
                raise ContractError('GLOBAL_MANIFEST_INTEGRITY', locator)
        return path.read_bytes()
    except OSError as error:
        raise ContractError('GLOBAL_MANIFEST_UNAVAILABLE', locator) from error


def read_global_seal(package_root):
    data = _read_seal_artifact(package_root, 'spec/seal_v3.json', '$.seal')
    if hashlib.sha256(data).hexdigest() != SPEC_SEAL_SHA256:
        raise ContractError('GLOBAL_MANIFEST_INTEGRITY', '$.seal')
    # Only the pinned, validated v3 document can reach the parser.
    return json.loads(data)


def read_sealed_member(package_root, seal, relative):
    locator = '$.seal.files[' + json.dumps(relative) + ']'
    data = _read_seal_artifact(package_root, relative, locator)
    if hashlib.sha256(data).hexdigest() != seal['files'][relative]:
        raise ContractError('GLOBAL_MANIFEST_INTEGRITY', locator)
    return data


@lru_cache(maxsize=1)
def _schema_definitions():
    data = read_sealed_member(PACKAGE_ROOT, read_global_seal(PACKAGE_ROOT), SCHEMA_FILE)
    return json.loads(data)['$defs']


@lru_cache(maxsize=1)
def get_policy():
    data = read_sealed_member(PACKAGE_ROOT, read_global_seal(PACKAGE_ROOT), POLICY_FILE)
    return json.loads(data)


def __getattr__(name):
    # Preserve v0.1's attribute names while allowing a cold CLI to report bad artifacts.
    if name == 'SCHEMAS':
        return _schema_definitions()
    if name == 'POLICY':
        return get_policy()
    raise AttributeError(name)


def _checked_core_files():
    seal = read_global_seal(PACKAGE_ROOT)
    return {name: read_sealed_member(PACKAGE_ROOT, seal, name)
            for name in (SCHEMA_FILE, POLICY_FILE, REGISTRY_FILE)}


def check_global_integrity():
    _checked_core_files()


def valid_product_id(value):
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]*', value) is not None


def _matches_type(v, t):
    return {'object': isinstance(v, Mapping), 'array': isinstance(v, (list, tuple)),
            'string': isinstance(v, str), 'number': isinstance(v, (int, float)) and not isinstance(v, bool),
            'integer': isinstance(v, int) and not isinstance(v, bool), 'null': v is None,
            'boolean': isinstance(v, bool)}.get(t, False)

def _check(v, schema, loc):
    if '$ref' in schema:
        return _check(v, _schema_definitions()[schema['$ref'].rsplit('/', 1)[-1]], loc)
    if 'anyOf' in schema:
        errors = []
        for s in schema['anyOf']:
            try:
                _check(v, s, loc)
                return
            except ContractError as error:
                errors.append(error)
        # Retain precise nested locators instead of a nullable union parent.
        raise max(errors, key=lambda error: len(error.locator))
    if 'enum' in schema and (v not in schema['enum'] or isinstance(v, (dict, list))):
        raise ContractError('SCHEMA_VERSION' if loc.endswith('.schema') else 'SCHEMA_VALUE', loc)
    if 'type' in schema:
        ts = schema['type'] if isinstance(schema['type'], list) else [schema['type']]
        if not any(_matches_type(v, t) for t in ts):
            raise ContractError('SCHEMA_VALUE', loc)
    if isinstance(v, Mapping):
        for k in schema.get('required', []):
            if k not in v:
                raise ContractError('SCHEMA_REQUIRED', loc + '.' + k)
        props = schema.get('properties', {})
        for k in v:
            patterns = [rule for pattern, rule in schema.get('patternProperties', {}).items() if re.fullmatch(pattern, k)]
            if k not in props and not patterns and schema.get('additionalProperties') is False:
                raise ContractError('SCHEMA_UNKNOWN', loc + '.' + str(k))
            if k in props:
                _check(v[k], props[k], loc + '.' + k)
            for rule in patterns:
                _check(v[k], rule, loc + '.' + k)
    if isinstance(v, (list, tuple)):
        if len(v) < schema.get('minItems', 0) or len(v) > schema.get('maxItems', math.inf):
            raise ContractError('SCHEMA_VALUE', loc)
        for i, x in enumerate(v):
            if 'items' in schema:
                _check(x, schema['items'], loc + '[' + str(i) + ']')
    if isinstance(v, str):
        if (schema.get('minLength', 0) > 0 and not v.strip()) or len(v) < schema.get('minLength', 0) or ('pattern' in schema and not re.fullmatch(schema['pattern'], v)):
            raise ContractError('SCHEMA_VALUE', loc)
    if isinstance(v, (float, int)) and not isinstance(v, bool):
        if not math.isfinite(v) or v < schema.get('minimum', -math.inf):
            raise ContractError('SCHEMA_VALUE', loc)

def validate(record, type_name, *, locator='$'):
    schemas = _schema_definitions()
    if type_name not in schemas:
        raise ContractError('UNSUPPORTED_SCHEMA', locator)
    _check(record, schemas[type_name], locator)
    return freeze(record)

def rational(v, locator):
    try:
        return Fraction(v)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        raise ContractError('INVALID_COORDINATE', locator)

def require_request(configuration, operation=None):
    check_global_integrity()
    try:
        c = validate(configuration, 'Configuration')
    except ContractError as error:
        raise ContractError(error.reason, '$.configuration' + error.locator[1:], error.disposition)
    policy = get_policy()
    if c['version'] not in policy['configuration_versions']:
        raise ContractError('UNSUPPORTED_CONFIGURATION_VERSION', '$.configuration.version')
    if c['purpose'] not in policy['purposes'][c['profile']]:
        raise ContractError('PURPOSE_DENIED', '$.configuration.purpose')
    if c['operation'] not in policy['profiles'][c['profile']] or (operation and c['operation'] != operation):
        raise ContractError('UNSUPPORTED_OPERATION', '$.configuration.operation')
    if c['profile'] == 'synthetic_demo':
        for index, product in enumerate(c['modalities']):
            if not valid_product_id(product):
                raise ContractError('SCHEMA_VALUE', f'$.configuration.modalities[{index}]')
    if not c['modalities'] or len(set(c['modalities'])) != len(c['modalities']):
        raise ContractError('INVALID_CONFIGURATION', '$.configuration.modalities')
    if tuple(c['features']) != ('mean',):
        raise ContractError('FEATURE_NOT_ALLOWED', '$.configuration.features')
    if c['cross_tolerance'] is not None and rational(c['cross_tolerance'], '$.configuration.cross_tolerance') < 0:
        raise ContractError('INVALID_BOUND', '$.configuration.cross_tolerance')
    return c

def validate_batch(batch):
    b = validate(batch, 'ObservationBatch')
    n = len(b['coordinates'])
    for field in ('values', 'cells'):
        if len(b[field]) != n:
            raise ContractError('LENGTH_MISMATCH', '$.' + field)
    for field in ('artifact_id', 'source_version', 'release'):
        if b['source'][field] != b['identity'][field]:
            raise ContractError('SOURCE_IDENTITY_MISMATCH', '$.source.' + field)
    for field in ('product', 'modality'):
        if not valid_product_id(b[field]):
            raise ContractError('SCHEMA_VALUE', '$.' + field)
    for field, v in b['identity'].items():
        if v is not None and (not v.strip() or any(x in v for x in ('\n', '\r', '\t')) or (field != 'window' and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]*', v))):
            raise ContractError('SCHEMA_VALUE', '$.identity.' + field)
    coords = [rational(x, '$.coordinates') for x in b['coordinates']]
    for i, x in enumerate(coords):
        if x in coords[:i]:
            raise ContractError('DUPLICATE_KEY', '$.coordinates[' + str(i) + ']')
        if i and x <= coords[i - 1]:
            raise ContractError('INCONSISTENT_GRID', '$.coordinates[' + str(i) + ']')
    previous_end = None
    for i, cell in enumerate(b['cells']):
        a, z = (rational(x, '$.cells[' + str(i) + ']') for x in cell)
        if a >= z or (previous_end is not None and a < previous_end):
            raise ContractError('INCONSISTENT_CELLS', '$.cells[' + str(i) + ']')
        if not a <= coords[i] < z:
            raise ContractError('INCONSISTENT_GRID', '$.coordinates[' + str(i) + ']')
        previous_end = z
    # Contradictory claims and observed/nonfinite values are malformed, before sufficiency.
    states = {}
    for i, claim in enumerate(b['claims']):
        loc = '$.claims[' + str(i) + ']'
        if claim['sample'] >= n or claim['product'] != b['product']:
            raise ContractError('INCONSISTENT_CLAIM', loc)
        key = (claim['predicate_id'], claim['product'], claim['sample'])
        if key in states and states[key] != claim['state']:
            raise ContractError('CONFLICTING_CLAIMS', loc)
        states[key] = claim['state']
        if claim['predicate_id'] == get_policy()['predicate_id'] and claim['state'] == 'observed':
            v = b['values'][claim['sample']]
            if not isinstance(v, (float, int)) or isinstance(v, bool) or not math.isfinite(v):
                raise ContractError('PREDICATE_CONTRADICTION', '$.values[' + str(claim['sample']) + ']')
    t = b['time']
    if t['mapping'] is not None and rational(t['mapping']['scale'], '$.time.mapping.scale') <= 0:
        raise ContractError('INVALID_SCALE', '$.time.mapping.scale')
    for field in ('coordinate_uncertainty', 'physical_bound'):
        if t[field] is not None and rational(t[field], '$.time.' + field) < 0:
            raise ContractError('INVALID_BOUND', '$.time.' + field)
    return b

def check_identity(left, right):
    for k in _schema_definitions()['Identity']['required']:
        if left[k] != right[k]:
            raise ContractError('IDENTITY_MISMATCH', '$.identity.' + k)

def require_synthetic(batch, operation):
    core = _checked_core_files()
    if batch['source']['kind'] != 'synthetic' or operation not in batch['source']['permissions']:
        raise ContractError('PERMISSION_DENIED', '$.source.permissions')
    # Synthetic is an explicit offline source domain, never inferred from finite values.
    if batch['source']['adapter_version'] != 'synthetic/1' or not batch['source']['locator'].startswith('fixture:'):
        raise ContractError('PERMISSION_DENIED', '$.source.permissions')
    if batch['source']['sha256'] != semantic_hash({k:v for k,v in batch.items() if k != 'source'}):
        raise ContractError('HASH_MISMATCH', '$.source.sha256')
    registry = json.loads(core[REGISTRY_FILE])
    references = [(r, '$.lineage[' + str(i) + ']') for i,r in enumerate(batch['lineage'])]
    if not references:
        raise ContractError('DANGLING_LOCAL_REFERENCE', '$.lineage')
    if batch['time']['mapping'] is not None:
        references.append((batch['time']['mapping']['evidence_ref'], '$.time.mapping.evidence_ref'))
    if batch['time']['accuracy_evidence'] is not None:
        references.append((batch['time']['accuracy_evidence'], '$.time.accuracy_evidence'))
    references += [(c['evidence_ref'], '$.claims[' + str(i) + '].evidence_ref') for i,c in enumerate(batch['claims'])]
    checked_files = {}
    for reference, locator in references:
        entry = registry.get(reference)
        if entry is None:
            raise ContractError('DANGLING_LOCAL_REFERENCE', locator)
        path = PACKAGE_ROOT / entry['path']
        if path.is_symlink() or not path.is_file() or PACKAGE_ROOT not in path.resolve().parents:
            raise ContractError('DANGLING_LOCAL_REFERENCE', locator)
        if path not in checked_files:
            try:
                checked_files[path] = file_hash(path)
            except OSError as error:
                raise ContractError('DANGLING_LOCAL_REFERENCE', locator) from error
        if checked_files[path] != entry['sha256']:
            raise ContractError('HASH_MISMATCH', locator)


def validate_window(window):
    w=validate(window,'WindowSpec')
    if rational(w['start'],'$.window.start') >= rational(w['end'],'$.window.end'):
        raise ContractError('INVALID_WINDOW','$.window')
    return w

def require_archival_request(configuration):
    check_global_integrity()
    try:
        c=validate(configuration,'Configuration')
    except ContractError as error:
        raise ContractError(error.reason,'$.configuration'+error.locator[1:],error.disposition)
    policy = get_policy()
    if c['version'] not in policy['configuration_versions']:
        raise ContractError('UNSUPPORTED_CONFIGURATION_VERSION','$.configuration.version')
    if c['purpose'] not in policy['purposes'][c['profile']]:
        raise ContractError('PURPOSE_DENIED','$.configuration.purpose')
    if c['profile']!='archival_inspection' or c['operation']!='archival_inspect':
        raise ContractError('UNSUPPORTED_OPERATION','$.configuration.operation')
    if list(c['features'])!=policy['archival_features']:
        raise ContractError('FEATURE_NOT_ALLOWED','$.configuration.features')
    if list(c['modalities'])!=policy['archival_configurations']:
        raise ContractError('INVALID_CONFIGURATION','$.configuration.modalities')
    return c
