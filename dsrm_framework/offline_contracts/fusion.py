"""M5: explicit unimodal pass-through / ordered concatenation, with entry-point gates."""
from collections.abc import Iterable, Mapping, Set

from .contracts import (ContractError, validate_batch, validate, require_request, require_synthetic,
                        check_identity, sealed_content, semantic_hash, thaw, validate_window,
                        valid_product_id)
from .gates import cross_sensor
from .features import mean


def _selected_records(records, modalities, collection):
    """Validate routing information before ignoring an unselected product."""
    location = '$.' + collection
    if not isinstance(records, Iterable) or isinstance(records, (Mapping, str, bytes, bytearray, memoryview, Set)):
        raise ContractError('SCHEMA_VALUE', location)
    selected = []
    for index, record in enumerate(records):
        item = f'{location}[{index}]'
        if not isinstance(record, Mapping):
            raise ContractError('SCHEMA_VALUE', item)
        field = 'product'
        if collection == 'blocks' and record.get('schema') == 'ArchiveBundle/1':
            field = 'configuration'
        if field not in record:
            raise ContractError('SCHEMA_REQUIRED', f'{item}.{field}')
        name = record[field]
        if not valid_product_id(name):
            raise ContractError('SCHEMA_VALUE', f'{item}.{field}')
        if name in modalities:
            selected.append(record)
    return selected


def from_batches(batches, window, configuration):
    # Reject malformed required inputs/requests before any insufficiency assessment.
    c=require_request(configuration,'assemble'); w=validate_window(window)
    if c['profile']!='synthetic_demo':raise ContractError('PERMISSION_DENIED','$.source.permissions')
    by_product = {}
    for raw in _selected_records(batches, c['modalities'], 'batches'):
        preliminary=validate(raw,'ObservationBatch')
        check_identity(preliminary['identity'],w['identity'])
        if preliminary['time']['common_origin'] is not None and w['common_origin'] is not None and preliminary['time']['common_origin']!=w['common_origin']:
            raise ContractError('ORIGIN_MISMATCH','$.time.common_origin')
        b=validate_batch(raw)
        if b['product'] in by_product:raise ContractError('DUPLICATE_KEY','$.batches')
        by_product[b['product']]=b
        require_synthetic(b, 'assemble')
    for p in c['modalities']:
        if p not in by_product:raise ContractError('MISSING_MODALITY',disposition='ABSTAIN')
    selected=[by_product[p] for p in c['modalities']]
    for b in selected:
        if b['availability']!='present':raise ContractError('UNUSABLE_MODALITY',disposition='ABSTAIN')
    cross_sensor(selected,c)
    blocks=[]
    for b in selected:
        child=thaw(c);child.update(operation='mean',modalities=[b['product']])
        blocks.append(mean(b,w,child))
    return assemble(blocks,w,c)

def assemble(blocks, window, configuration):
    """Re-check source permissions, content, identity and full evidence at direct entry.

    A caller-supplied assessment or renamed profile confers no authority. ArchiveBundle
    is never a synthetic FeatureBlock; source permissions are checked before schema.
    """
    c = require_request(configuration, 'assemble')
    w = validate_window(window)
    by_product={}
    for raw in _selected_records(blocks, c['modalities'], 'blocks'):
        source = raw.get('source')
        if raw.get('schema') == 'ArchiveBundle/1' or (isinstance(source, Mapping) and source.get('kind') == 'archive'):
            raise ContractError('PERMISSION_DENIED', '$.source.permissions')
        b=validate(raw,'FeatureBlock')
        if b['content_hash']!=sealed_content(b):raise ContractError('HASH_MISMATCH','$.content_hash')
        require_synthetic(b['evidence'],'assemble')
        if b['profile']!='synthetic_demo' or b['purpose']!=c['purpose'] or 'assemble' not in b['permissions']:
            raise ContractError('PERMISSION_DENIED','$.permissions')
        if b['transform_version']!='synthetic_mean/1':raise ContractError('UNSUPPORTED_TRANSFORM','$.transform_version')
        if b['product'] in by_product:raise ContractError('DUPLICATE_KEY','$.blocks')
        check_identity(b['identity'],w['identity'])
        if thaw(b['window'])!=thaw(w):raise ContractError('WINDOW_MISMATCH','$.window')
        child=thaw(c);child.update(operation='mean',modalities=[b['product']])
        verified=mean(b['evidence'],w,child)
        # Recomputing the permitted synthetic transform verifies values, audit and lineage.
        # It never parses or computes an archival value.
        if thaw(verified)!=thaw(b):raise ContractError('STALE_PROVENANCE','$.lineage')
        by_product[b['product']]=b
    for p in c['modalities']:
        if p not in by_product:raise ContractError('MISSING_MODALITY',disposition='ABSTAIN')
    selected=[by_product[p] for p in c['modalities']]
    cross_sensor([b['evidence'] for b in selected],c)
    names=[];vector=[];boundaries=[]
    for b in selected:
        start=len(vector);names.extend(b['names']);vector.extend(b['values']);boundaries.append([start,len(vector)])
    out={'schema':'SyntheticBundle/1','kind':'analytical_bundle','profile':'synthetic_demo',
         'purpose':c['purpose'],'permissions':['assemble'],'names':names,'vector':vector,
         'boundaries':boundaries,'identity':thaw(w['identity']),'window':[w['start'],w['end']],
         'audit':{'window_spec':thaw(w),'blocks':[{'product':b['product'],'source':thaw(b['source']),
                  'origin':b['evidence']['origin'],'device_id':b['evidence']['device_id'],
                  'availability':b['evidence']['availability'],'time':thaw(b['evidence']['time']),
                  'claims':thaw(b['evidence']['claims']),'block_hash':b['content_hash']} for b in selected]},
         'lineage':[b['content_hash'] for b in selected]+[semantic_hash(c)],'content_hash':''}
    out['content_hash']=sealed_content(out)
    return validate(out,'SyntheticBundle')
