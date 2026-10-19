"""Combine independent prefill/input proof with native cadence/empty-step proof."""
import json
from pathlib import Path

from prepare_partition import HERE,sha
from audit_cast_mixed_history import audit
from audit_prefill_single_history import validate as validate_prefill


def verify_cadence(native,coalescing):
    assert len(native)==len(coalescing) and native
    forced=0;previous_step=None
    for a,b in zip(native,coalescing,strict=True):
        assert a['scheduled']==b['scheduled'] and a['total_tokens']==b['total_tokens']
        if previous_step is not None:assert b['step']==previous_step+1
        previous_step=b['step']
        before,after=b['next_decode_eligible_before'],b['next_decode_eligible_after']
        if b['coalesced_empty']:
            forced+=1
            assert a['phase']==b['phase']=='mixed6' and b['effective_token_budget']==0
            assert a['total_tokens']==0 and not a['scheduled'] and before==after
            assert len(b['ready_request_ids'])==1 and b['later_request_ids']
            assert 1<=b['consecutive_coalesced_empty_steps']<=5
            assert all(before[k]<=b['step'] for k in b['ready_request_ids'])
            assert all(before[k]>b['step'] for k in b['later_request_ids'])
        else:assert b['effective_token_budget']==1024
        for key in a['scheduled']:
            state=a['token_state_before'][key]
            if state['computed']>=state['prompt']:
                assert b['step']>=before[key] and after[key]==b['step']+6
    return dict(qualified=forced>0,coalesced_native_empty_steps=forced,all_logged_empty_steps_preserved=True,
        native_decode_eligibility_verified=True,
        scope='One-to-one native/coalescing scheduler records, consecutive native step numbers, unchanged eligibility on forced empties and original6-step eligibility after each decoded request. Actual native EngineCore method/CPU tests establish the unchanged empty dispatch path; this is not a new GPU forward.')


def validate(run,spec):
    result=validate_prefill(run,spec)
    read=lambda p:list(map(json.loads,p.read_text().splitlines()))
    cadence=verify_cadence(read(run/'request_pipeline_steps.jsonl'),read(run/'decode_coalescing_steps.jsonl'))
    result['native_cadence_proof']=cadence;result['qualified'] &=cadence['qualified']
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py')
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    result['coalescing_auditor_sha256']=sha(source);return result


if __name__=='__main__':
    audit(label='adk-31b-prefill-coalesced-history-20261018-v1',stem='prefill_coalesced_history',extra_validator=validate)
