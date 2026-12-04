"""M4: strict complete-window synthetic arithmetic mean; no physiological extraction."""
from fractions import Fraction as Q
import math
from .contracts import (ContractError, thaw, validate, sealed_content, semantic_hash)
from .gates import prepare, window_indices, state_sequence

def mean(batch, window, configuration):
    b,w,c,mapped,cells=prepare(batch,window,configuration,'mean')
    selected=window_indices(b,w,mapped,cells); states=state_sequence(b)
    if any(states[i]!='observed' for i in selected):
        raise ContractError('INCOMPLETE_VALIDITY', disposition='ABSTAIN')
    if b['value_unit'] is None:
        raise ContractError('UNRESOLVED_UNITS', disposition='ABSTAIN')
    values=[b['values'][i] for i in selected]
    if any(not isinstance(x,(int,float)) or isinstance(x,bool) or not math.isfinite(x) for x in values):
        raise ContractError('PREDICATE_CONTRADICTION', '$.values')
    value=float(sum(Q(str(x)) for x in values)/len(values))
    block={'schema':'FeatureBlock/1','source':thaw(b['source']),'identity':thaw(b['identity']),
           'product':b['product'],'names':[b['product']+':mean'],'values':[value],
           'units':[b['value_unit']],'window':thaw(w),'transform_version':'synthetic_mean/1',
           'evidence':thaw(b),'permissions':sorted(set(b['source']['permissions']) & {'mean','assemble'}),
           'profile':c['profile'],'purpose':c['purpose'],
           'lineage':list(b['lineage'])+[semantic_hash(b),semantic_hash(w),semantic_hash(c)],'content_hash':''}
    block['content_hash']=sealed_content(block)
    return validate(block,'FeatureBlock')
