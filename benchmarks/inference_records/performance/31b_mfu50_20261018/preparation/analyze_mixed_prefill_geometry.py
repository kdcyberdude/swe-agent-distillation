"""Join retained API request IDs to their first-token scheduler batches."""
import json
from pathlib import Path

from prepare_partition import ROOT,HERE,sha,save


def analyze():
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-cast-mixed-history-20261018-v1'
    run=Path(json.loads((job/'worker/campaign_location.json').read_text())['directory'])
    spec_path=HERE/'cast_mixed_history_spec_v1.json';spec=json.loads(spec_path.read_text())
    path=Path(spec['data']);assert sha(path)==spec['data_sha256'];data=json.loads(path.read_text())
    responses=run/'natural_pipeline/responses.jsonl';steps_path=run/'request_pipeline_steps.jsonl'
    replies=[json.loads(l) for l in responses.read_text().splitlines()];steps=[json.loads(l) for l in steps_path.read_text().splitlines()]
    assert len(replies)==12 and {(r['phase'],r['session']) for r in replies}=={(p,i) for p in ('serial_before','mixed6') for i in range(6)}
    records={}
    for row in replies:
        phase,index=row['phase'],row['session'];prefix=row['reply']['id']+'-0-'
        selected=[(s,k) for s in steps if s['phase']==phase for k in s['scheduled'] if k.startswith(prefix)]
        assert len({k for _,k in selected})==1
        prompt=len(data['sessions'][index]['turns'][0]['prompt_token_ids']);cumulative=0;first=None
        for step,key in selected:
            assert step['total_tokens']==sum(step['scheduled'].values())
            own=step['scheduled'][key];cumulative+=own
            if cumulative>=prompt:
                assert cumulative==prompt and row['before_ns']<=step['monotonic_ns']<=row['after_ns']
                first=dict(prompt_tokens=prompt,final_prefill_own_tokens=own,
                    final_prefill_total_scheduled_tokens=step['total_tokens'],final_prefill_requests=len(step['scheduled']),
                    other_request_tokens=step['total_tokens']-own);break
        assert first is not None;records[phase,index]=first
    paired=[dict(session=i,native=records['serial_before',i],mixed=records['mixed6',i],
        final_prefill_batch_size_changed=records['serial_before',i]['final_prefill_total_scheduled_tokens']!=records['mixed6',i]['final_prefill_total_scheduled_tokens']) for i in range(6)]
    result=dict(posthoc_diagnostic_only=True,paired_final_prefill_scheduler_geometry=paired,
        all_six_final_prefill_batch_sizes_changed=all(r['final_prefill_batch_size_changed'] for r in paired),
        actual_projection_kernel_M_proven=False,arithmetic_root_cause_proven=False,mixed_candidate_qualified=False,
        scope='Exact retained API-ID/scheduler-ID prefix join at cumulative uncached prompt completion. Scheduler counts alone do not prove physical Marlin/attention/head shapes or which operator caused the failed first-token probabilities. Hypothesis: isolate prefill model batches to preserve original chunk geometry while permitting decode-only batching. No gate relaxation or new GPU admission.',
        source_sha256={str(p):sha(p) for p in (spec_path,path,responses,steps_path,Path(__file__).resolve())})
    save(HERE/'cast_mixed_final_prefill_geometry_v1.json',result)
    print(json.dumps(result))


if __name__=='__main__':analyze()
