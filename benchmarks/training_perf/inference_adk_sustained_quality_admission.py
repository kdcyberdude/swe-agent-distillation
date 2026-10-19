"""Bind a provisional600s diagnostic or qualified run to exact quality evidence."""
import hashlib
import json
from pathlib import Path


def configuration_signature(spec):
    settings=dict(image_id=spec['image_id'],overrides={k:v for k,v in spec['overrides'].items() if k!='port'},
        serving_gpu_uuids=spec['serving_gpu_uuids'],pp_layer_partition=spec['pp_layer_partition'],model_config_sha256=spec['model_config_sha256'],
        weight_bytes=spec['weight_bytes'],weight_mtime_ns=spec['weight_mtime_ns'],quality_admission_sha256=spec['quality_admission_sha256'])
    return hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()


def verify_quality_coverage(spec):
    path=Path(spec['full_quality_coverage']);data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=spec['full_quality_coverage_sha256']:
        raise ValueError('Independent quality coverage changed')
    proof=json.loads(data)
    count=proof['independently_qualified_cases'];correct=proof['qualified_original_correct_cases']
    if (proof['original_cases']!=1501 or proof['required_original_correct_cases']!=1458
            or proof['first_responses_observed']!=count or not 174<=count<=1501
            or not 0<=correct<=min(count,1458) or proof['remaining_cases']!=1501-count
            or proof['native_correct_candidate_incorrect']
            or proof['configuration_signatures']!=[configuration_signature(spec)]):
        raise ValueError('Require unique loss-free independently audited responses from this exact configuration')
    complete=count==1501 and correct==1458 and proof['remaining_cases']==0
    if proof['full_quality_qualified'] is not complete or proof['full_corpus_complete'] is not complete:
        raise ValueError('Full-quality status disagrees with actual coverage obligations')
    provisional=spec.get('provisional_sustained_diagnostic',False)
    if type(provisional) is not bool or not complete and not provisional:
        raise ValueError('Incomplete quality permits only an explicit provisional performance diagnostic')
    return dict(full_quality_qualified=complete,independently_qualified_cases=count,
                provisional_sustained_diagnostic=provisional,configuration_signature=configuration_signature(spec),
                scope='Provisional timing cannot qualify quality or promotion; all1501/all1458 remain mandatory for final success.')
