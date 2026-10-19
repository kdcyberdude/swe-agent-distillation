"""Reconstruct selective admission from cumulative scheduled input counts."""
import json
from pathlib import Path

from prepare_partition import HERE,sha
from audit_cast_mixed_history import audit


def reconstruct(prompts,responses,steps):
    signatures={};decode_batches=[];phase_keys=[]
    for phase in ('serial_before','mixed6','serial_after'):
        replies=[r for r in responses if r['phase']==phase]
        if not replies:continue
        assert len(replies)==6 and {r['session'] for r in replies}==set(range(6))
        phase_keys.append(phase);seen={};counts={r['session']:0 for r in replies};chunks={i:[] for i in counts}
        ids={r['reply']['id']+'-0-':r['session'] for r in replies}
        for row in steps:
            if row['phase']!=phase or not row['total_tokens']:continue
            assert row['total_tokens']==sum(row['scheduled'].values()) and 0<row['total_tokens']<=1024
            assert row['prefill_guard_enabled']==(phase=='mixed6') and row['isolated'] is False
            prefill=[];selected_sessions=[]
            for key,n in row['scheduled'].items():
                matches=[i for prefix,i in ids.items() if key.startswith(prefix)];assert len(matches)==1
                i=matches[0];selected_sessions.append(i);seen.setdefault(i,key);assert seen[i]==key
                state=row['token_state_before'][key];start=counts[i];length=len(prompts[i])
                assert state['prompt']==length
                if start<length:
                    assert state['computed']==start and 0<n<=length-start
                    prefill.append(key);chunks[i].append((start,n))
                else:assert state['computed']>=length and n==1
                counts[i]+=n
            assert prefill==row['scheduled_prefill_ids']
            if prefill:
                assert len(row['scheduled'])==1
                if phase=='mixed6':assert row['used_single_request_schedule']
            elif phase=='mixed6' and len(row['scheduled'])>1:
                decode_batches.append(dict(requests=len(row['scheduled']),tokens=row['total_tokens']))
            assert len(selected_sessions)==len(set(selected_sessions))
        assert set(seen)==set(range(6)) and all(sum(n for _,n in chunks[i])==len(prompts[i]) for i in range(6))
        signatures[phase]=chunks
    assert 'serial_before' in signatures and 'mixed6' in signatures
    matches={phase:all(signatures[phase][i]==signatures['serial_before'][i] for i in range(6)) for phase in phase_keys}
    return dict(qualified=bool(decode_batches) and all(matches.values()),cumulative_input_counts_independently_reconstructed=True,
        all_observed_prefill_batches_singleton=True,per_phase_prefill_chunks=signatures,
        per_phase_chunks_match_serial_before=matches,actual_decode_batch_count=len(decode_batches),
        maximum_decode_batch_requests=max((r['requests'] for r in decode_batches),default=0),
        scope='API-ID/scheduler-ID join and independent cumulative input counts. Prefill start/count metadata is checked against those counts; native decode requires one input per request. Actual compiled kernel shapes are not inferred.')


def validate(run,spec):
    read=lambda p:list(map(json.loads,p.read_text().splitlines()))
    data=json.loads(Path(spec['data']).read_text());assert sha(Path(spec['data']))==spec['data_sha256']
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py')
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    result=reconstruct([s['turns'][0]['prompt_token_ids'] for s in data['sessions']],
        read(run/'natural_pipeline/responses.jsonl'),read(run/'request_pipeline_steps.jsonl'))
    result['auditor_sha256']=sha(source);return result


if __name__=='__main__':
    audit(label='adk-31b-prefill-single-decode-batch-20261018-v1',stem='prefill_single_history',extra_validator=validate)
