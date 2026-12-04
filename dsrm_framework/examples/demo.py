"""Two invented streams on an ideal shared clock. Run with python -m examples.demo."""
import json
from pathlib import Path

from offline_contracts.adapters import normalize
from offline_contracts.contracts import get_policy, semantic_hash, thaw
from offline_contracts.fusion import from_batches

REF = 'fixture:example'
IDENTITY = dict(experiment='demo', source_version='1', artifact_id='pair',
                participant='invented', session='s', trial='t', window='w', release=None)
WINDOW = dict(schema='WindowSpec/1', identity=IDENTITY, common_origin='zero', start='0', end='2')
CONFIG = dict(schema='Configuration/1', version='1', profile='synthetic_demo',
              purpose='software_demonstration', operation='assemble',
              modalities=['right', 'left'], features=['mean'], cross_tolerance='0')


def batch(name):
    values = json.loads(Path(__file__).with_name('assumptions.json').read_text())[name]
    timing = dict(schema='TimeEvidence/1', units='s', origin='zero', clock_id='ideal',
                  common_origin='zero', coordinate_uncertainty='0', physical_bound='0',
                  bound_kind='bound', accuracy_evidence=REF,
                  mapping=dict(kind='affine', acts_on='normalized', scale='1', offset='0', evidence_ref=REF))
    claims = [dict(sample=i, product=name, predicate_id=get_policy()['predicate_id'],
                   state='observed', evidence_ref=REF) for i in range(2)]
    raw = dict(schema='ObservationBatch/1', identity=IDENTITY, product=name, modality=name,
               origin='synthetic', availability='present', device_id=name, time=timing,
               coordinates=['1/2', '3/2'], cells=[['0','1'], ['1','2']], values=values,
               value_unit='arbitrary', claims=claims, lineage=[REF])
    raw['source'] = dict(schema='SourceRef/1', kind='synthetic', adapter_version='synthetic/1',
                         locator=REF, permissions=['mean','assemble','support','map'], source_version='1',
                         artifact_id='pair', release=None, sha256=semantic_hash(raw))
    return normalize('columns', raw)


def demo():
    return from_batches([batch('left'), batch('right')], WINDOW, CONFIG)


if __name__ == '__main__':
    print(json.dumps(thaw(demo()), indent=2))
