"""M3: operation-scoped timing, support and validity gates using supplied evidence."""
from fractions import Fraction as Q
from .contracts import (ContractError, get_policy, validate, validate_batch, require_request,
                        require_synthetic, rational, check_identity, validate_window)

def membership(t, u, start, end):
    if u < 0 or start >= end:
        raise ContractError('INVALID_BOUND', '$.membership')
    if t - u >= start and t + u < end:
        return 'included'
    if t + u < start or t - u >= end:
        return 'excluded'
    return 'ambiguous'

def map_coordinates(batch):
    b = validate_batch(batch)
    require_synthetic(b, 'map')
    t = b['time']
    if t['units'] is None:
        raise ContractError('UNRESOLVED_UNITS', disposition='ABSTAIN')
    if t['origin'] is None or t['clock_id'] is None or t['common_origin'] is None:
        raise ContractError('UNRESOLVED_ORIGIN', disposition='ABSTAIN')
    if t['mapping'] is None:
        raise ContractError('UNRESOLVED_MAPPING', disposition='ABSTAIN')
    if t['coordinate_uncertainty'] is None:
        raise ContractError('UNRESOLVED_UNCERTAINTY', disposition='ABSTAIN')
    m = t['mapping']; scale = Q(m['scale']); offset = Q(m['offset'])
    unit_scale = Q(1, 1000) if t['units'] == 'ms' else Q(1)
    return {'coordinates': [str(Q(x) * unit_scale * scale + offset) for x in b['coordinates']],
            'uncertainty': str(Q(t['coordinate_uncertainty']) * unit_scale * scale),
            'unit': 's', 'lineage': [m['evidence_ref']]}

def state_sequence(batch):
    b = validate_batch(batch)
    states = ['unknown'] * len(b['values'])
    for c in b['claims']:
        if c['predicate_id'] == get_policy()['predicate_id']:
            states[c['sample']] = c['state']
    return states

def encode_states(states):
    runs = []
    for i, state in enumerate(states):
        if state not in ('observed', 'invalid', 'unknown'):
            raise ContractError('SCHEMA_VALUE', '$.states[' + str(i) + ']')
        if runs and runs[-1][2] == state:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1, state])
    return runs

def decode_states(runs, length):
    states = []; cursor = 0
    for a, z, state in runs:
        if a != cursor or z <= a or z > length or state not in ('observed', 'invalid', 'unknown'):
            raise ContractError('INCONSISTENT_RUNS', '$.runs')
        states.extend([state] * (z - a)); cursor = z
    if cursor != length:
        raise ContractError('LENGTH_MISMATCH', '$.runs')
    return states

def roundtrip(states):
    return decode_states(encode_states(states), len(states))

def prepare(batch, window, configuration, operation):
    # Validate all required contracts before considering evidential sufficiency.
    b = validate_batch(batch); w = validate_window(window)
    c = require_request(configuration, operation)
    require_synthetic(b, operation)
    if c['profile'] != 'synthetic_demo':
        raise ContractError('PERMISSION_DENIED', '$.source.permissions')
    check_identity(b['identity'], w['identity'])
    if tuple(c['modalities']) != (b['product'],):
        raise ContractError('INVALID_CONFIGURATION', '$.configuration.modalities')
    if b['time']['common_origin'] is not None and w['common_origin'] is not None and b['time']['common_origin'] != w['common_origin']:
        raise ContractError('ORIGIN_MISMATCH', '$.time.common_origin')
    a, z = Q(w['start']), Q(w['end'])
    if a >= z:
        raise ContractError('INVALID_WINDOW', '$.window')
    if b['availability'] != 'present':
        raise ContractError('UNUSABLE_MODALITY', disposition='ABSTAIN')
    mapped = map_coordinates(b)
    if w['common_origin'] is None:
        raise ContractError('UNRESOLVED_ORIGIN', disposition='ABSTAIN')
    t=b['time']; scale=Q(t['mapping']['scale']); unit_scale=Q(1,1000) if t['units']=='ms' else Q(1)
    cells=[(Q(x)*unit_scale*scale+Q(t['mapping']['offset']),Q(y)*unit_scale*scale+Q(t['mapping']['offset'])) for x,y in b['cells']]
    return b,w,c,mapped,cells

def window_indices(batch, window, mapped, cells):
    a,z=Q(window['start']),Q(window['end']); u=Q(mapped['uncertainty'])
    chosen=[]
    for i,t in enumerate(mapped['coordinates']):
        state=membership(Q(t),u,a,z)
        if state=='ambiguous':
            raise ContractError('AMBIGUOUS_MEMBERSHIP', disposition='ABSTAIN')
        if state=='included':chosen.append(i)
    # Require complete nominal cells exactly tiling the requested window.
    cursor=a
    for i in chosen:
        x,y=cells[i]
        if x!=cursor or y>z:
            raise ContractError('INCOMPLETE_MEMBERSHIP', disposition='ABSTAIN')
        cursor=y
    if cursor!=z or not chosen:
        raise ContractError('INCOMPLETE_MEMBERSHIP', disposition='ABSTAIN')
    return chosen

def support(batch, window, configuration):
    b,w,c,mapped,cells=prepare(batch,window,configuration,'support')
    # Nominal-cell bookkeeping does not assert physical membership or require cross-clock accuracy.
    a,z=Q(w['start']),Q(w['end']); totals={s:Q(0) for s in ('observed','invalid','unknown')}; states=state_sequence(b);cursor=a
    for i,(x,y) in enumerate(cells):
        if y<=a or x>=z:continue
        lo,hi=max(x,a),min(y,z)
        if lo!=cursor:raise ContractError('INCOMPLETE_SUPPORT', disposition='ABSTAIN')
        totals[states[i]]+=hi-lo;cursor=hi
    if cursor!=z:raise ContractError('INCOMPLETE_SUPPORT', disposition='ABSTAIN')
    return dict({s:str(v) for s,v in totals.items()},extent=str(z-a))

def cross_sensor(batches, configuration):
    if len(configuration['modalities'])<2:return
    tolerance=configuration['cross_tolerance']
    if tolerance is None:raise ContractError('UNRESOLVED_PHYSICAL_BOUND', disposition='ABSTAIN')
    # Fixture policy: each supplied product-to-common bound must meet tolerance.
    # This is not a pairwise physical validation or a real-data tolerance.
    for b in batches:
        t=b['time']
        if t['physical_bound'] is None or t['accuracy_evidence'] is None or t['bound_kind'] is None:
            raise ContractError('UNRESOLVED_PHYSICAL_BOUND', disposition='ABSTAIN')
        if Q(t['physical_bound'])>Q(tolerance):
            raise ContractError('TIMING_TOLERANCE', disposition='ABSTAIN')
