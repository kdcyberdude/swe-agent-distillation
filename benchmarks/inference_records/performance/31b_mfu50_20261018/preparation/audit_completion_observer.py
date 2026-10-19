"""Audit closed native GPU completion evidence without upgrading partial work."""
import json
from pathlib import Path
import runpy

from prepare_partition import ROOT, HERE, PERF, sha, save
from audit_partition import collector_closure
from audit_cast_quality import device_provenance
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_31b_long_context_screen_v2 import context, answers, validated
from inference_adk_flops import coefficients
from inference_adk_metrics import parse_metrics
from inference_adk_prefill_completion import window_bounds
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS, boards, hardware
from inference_adk_request_screen import matched
from inference_adk_sustained_quality_admission import verify_quality_coverage


def verify_steps(native, completed, responses):
    native=[r for r in native if r['total_tokens']]
    assert len(native)==len(completed) and native
    positions={};groups={}
    for sequence,(a,b) in enumerate(zip(native,completed,strict=True),1):
        assert b['sequence']==sequence and b['phase']=='completion_observed'
        assert a['phase']=='completion_observed' and a['isolated'] is False and a['pipeline_batches']==7 and a['token_budget']==1024
        assert b['before_ns']<=a['monotonic_ns']<=b['ready_ns']
        assert len(b['queries'])==len(a['scheduled'])==1 and 0<b['scheduled_tokens']==a['total_tokens']<=1024
        q=b['queries'][0];key=q['request_id'];count=a['scheduled'][key]
        assert count==b['scheduled_tokens'] and q['prompt_tokens']==31489
        assert q['begin']==positions.get(key,0) and q['end']==min(q['begin']+count,31489)
        positions[key]=q['end'];groups.setdefault(key,[]).append(q)
    assert len(positions)==len(responses) and all(v==31489 for v in positions.values())
    assigned=set()
    for row in responses:
        prefix=row['reply']['id']+'-0-'
        keys=[key for key in groups if key.startswith(prefix)]
        assert len(keys)==1 and keys[0] not in assigned
        assigned.add(keys[0])
    return dict(verified=True,completed_steps=len(completed),original_uncached_queries=len(responses)*31489,
                matched_response_ids=len(assigned),all_scheduled_model_steps_completed=True,
                scope='Every positive native scheduler step matched by order, request ID, count and host completion bounds. '
                      'Original prompt positions cover0..31489 once per returned natural reply; trailing async decode receives no prefill credit.')


def server_phase_rates(folder,responses):
    before=json.loads((folder/'after_warmup.metrics.json').read_text())['metrics']
    after=json.loads((folder/'after.metrics.json').read_text())['metrics']
    def delta(name):
        keys=[k for k in after if k.startswith('vllm:'+name+'{')]
        assert keys and all(k in before for k in keys)
        return sum(after[k]-before[k] for k in keys)
    measured=responses[6:];n=len(measured)
    assert delta('request_prefill_time_seconds_count')==delta('request_decode_time_seconds_count')==n
    prefill=delta('request_prefill_time_seconds_sum');decode=delta('request_decode_time_seconds_sum');assert prefill>0 and decode>0
    generated=sum(len(r['reply']['choices'][0]['token_ids']) for r in measured)
    return dict(measured_requests=n,uncached_prompt_tokens=n*31489,generated_tokens=generated,
        prefill_tokens_per_server_prefill_second=n*31489/prefill,decode_queries_excluding_first_per_server_decode_second=(generated-n)/decode,
        server_prefill_seconds=prefill,server_decode_seconds=decode,
        scope='All admitted measured natural responses, excluding six warmups; includes the final reply spanning fixed end. Phase rates have this explicit response scope, distinct from exact600s work/counter windows.')


def audit(seconds=12):
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py');archive.parent.mkdir(exist_ok=True)
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    assert seconds in (12,600)
    stem='cast_sustained_diagnostic' if seconds==600 else 'completion_observer'
    label='adk-31b-cast-sustained-diagnostic-20261018-v1' if seconds==600 else 'adk-31b-completion-observer-20261018-v1'
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label
    if not (job/'receipt.json').exists():print(json.dumps(dict(closed=False,label=label)));return
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    path=HERE/(stem+'_spec_v1.json');assert sha(path)==manifest['source_sha256'][str(path)]
    spec=json.loads(path.read_text());report=dict(closed=True,receipt=receipt,completion_observer_qualified=False,
        full_quality_qualified=False,sustained_50pct_qualified=False,promoted=False,independent_audit_source_sha256=sha(source))
    run=Path(json.loads((job/'worker/campaign_location.json').read_text())['directory'])
    read=lambda p:[json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []
    folder=run/'completion_screen';responses=read(folder/'responses.jsonl');requests=read(folder/'requests.jsonl')
    report['responses']=len(responses)
    try:
        assert receipt['exit_code']==0,'GPU proof did not close successfully; retain partial attempt'
        if seconds==600:
            report['quality_admission']=verify_quality_coverage(spec)
        for key in ('completion_scheduler_module','completion_ledger_module','flops_module'):
            assert sha(Path(spec[key]))==spec[key+'_sha256']
        original,reference=context(spec);expected=answers(spec)
        assert len(requests)==len(responses)>6
        first={};grades=[]
        for call,(request,row) in enumerate(zip(requests,responses,strict=True),1):
            index=12+(call-1)%6;warmup=call<=6
            assert request==dict(call=call,index=index,warmup=warmup,payload=dict(model=spec['overrides']['model'],prompt=original[index]['prompt_token_ids'],
                add_special_tokens=False,temperature=0.,seed=42,max_tokens=128,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5))
            assert (row['call'],row['index'],row['warmup'])==(call,index,warmup) and row['before_ns']<row['after_ns']
            if call>1:assert responses[call-2]['after_ns']<=row['before_ns']
            grade=validated(row['reply'],request['payload']['prompt'],reference[index],expected[index]);assert grade['public_grader_passed']
            if index in first:
                assert matched([first[index]],[row])
                assert all(first[index]['reply']['choices'][0][k]==row['reply']['choices'][0][k] for k in ('token_ids','text','finish_reason'))
            else:first[index]=row
            grades.append(dict(call=call,index=index,**grade))
        report['public_repeat_grades']=grades
        for label in ('before','after'):
            witness=json.loads((folder/(label+'.json')).read_text())['results'];verify_policy(witness);verify_placement(witness,spec['pp_layer_partition'])
            recorded=json.loads((folder/(label+'.metrics.json')).read_text());assert parse_metrics(recorded['raw'])==recorded['metrics']
            counters=[v for k,v in recorded['metrics'].items() if k.startswith('vllm:num_preemptions_total{')];assert counters and all(v==0 for v in counters)
        actual=json.loads((folder/'actual_workers.json').read_text())
        assert len(actual)==6 and {(r['rank'],r['uuid']) for r in actual}==set(enumerate(spec['serving_gpu_uuids']))
        raw=read(run/'request_pipeline_steps.jsonl');completed=read(run/'completed_model_steps.jsonl')
        report['model_step_completeness']=verify_steps(raw,completed,responses)
        fixed=json.loads((folder/'fixed_window.json').read_text());start=fixed['start_monotonic_ns'];end=fixed['end_monotonic_ns']
        assert fixed['seconds']==spec['completion_window_seconds']==seconds and end-start==seconds*10**9
        assert responses[5]['after_ns']<=start<=responses[6]['before_ns']
        assert all(r['before_ns']<end for r in responses[6:])
        observed=json.loads((run/'performance/window.json').read_text());assert observed['cleanup_before']['monotonic_ns']>=end
        ledger=coefficients(json.loads((Path(spec['overrides']['model_dir'])/'config.json').read_text()))
        assert ledger['projections_per_query']==58573455360 and ledger['head_per_sample']==2818572288
        bound=window_bounds(completed,ledger,start,end)
        result=json.loads((folder/'result.json').read_text());assert result['fixed_windows'][0]['bounds']==bound
        report['fixed_window']=fixed;report['prefill_bounds']=bound
        report['prefill_only_MFU_lower_pct']=100*bound['prefill_FLOPs_lower']/(seconds*sum(BF16_FP32_ACCUM_TFLOPS)*10**12)
        report['prefill_only_MFU_upper_pct']=100*bound['prefill_FLOPs_upper']/(seconds*sum(BF16_FP32_ACCUM_TFLOPS)*10**12)
        a,b=start/1e9,end/1e9
        report['fixed_window_power_energy']=boards(run/'performance/boards.csv',a,b,spec['serving_gpu_uuids'])
        report['fixed_window_hardware']=hardware(run/'performance',a,b,spec['serving_gpu_uuids'])
        assert report['fixed_window_power_energy']['min_power_coverage']>=.995 and report['fixed_window_hardware']['all_six_DRAM_PCIe_coverage_passed']
        report['device_provenance']=device_provenance(job,run,spec,a,b,report['fixed_window_hardware'])
        whole=json.loads((job/'whole_job_window.json').read_text());assert whole['start_monotonic']<a<b<whole['end_monotonic']
        report['whole_cold_model_power_energy']=boards(job/'whole_job_boards.csv',whole['start_monotonic'],whole['end_monotonic'],spec['serving_gpu_uuids'])
        assert report['whole_cold_model_power_energy']['min_power_coverage']>=.995
        report['whole_cold_model_seconds']=whole['end_monotonic']-whole['start_monotonic']
        if seconds==600:
            minute_windows=[]
            assert len(result['fixed_windows'])==11
            for i in range(10):
                left=start+i*60*10**9;right=left+60*10**9
                values=window_bounds(completed,ledger,left,right)
                recorded=result['fixed_windows'][i+1]
                assert recorded==dict(name=f'minute{i+1}',start_monotonic_ns=left,end_monotonic_ns=right,bounds=values)
                power=boards(run/'performance/boards.csv',left/1e9,right/1e9,spec['serving_gpu_uuids'])
                counters=hardware(run/'performance',left/1e9,right/1e9,spec['serving_gpu_uuids'])
                assert power['min_power_coverage']>=.995 and counters['all_six_DRAM_PCIe_coverage_passed']
                minute_windows.append(dict(minute=i+1,bounds=values,prefill_only_MFU_lower_pct=100*values['prefill_FLOPs_lower']/(60*sum(BF16_FP32_ACCUM_TFLOPS)*10**12),
                    prefill_only_MFU_upper_pct=100*values['prefill_FLOPs_upper']/(60*sum(BF16_FP32_ACCUM_TFLOPS)*10**12),power_energy=power,hardware=counters))
            report['minute_windows']=minute_windows
            report['all_fixed_windows_counter_power_coverage_passed']=True
            report['server_phase_rates']=server_phase_rates(folder,responses)
            inside=[r for r in responses if not r['warmup'] and start<=r['before_ns']<r['after_ns']<=end]
            overlap=[r for r in responses if not r['warmup'] and r['before_ns']<end and r['after_ns']>start]
            report['generated_tokens_per_fixed_wall_second_bounds']=dict(lower=sum(len(r['reply']['choices'][0]['token_ids']) for r in inside)/600,
                upper=sum(len(r['reply']['choices'][0]['token_ids']) for r in overlap)/600,
                scope='Client request/response containment bounds on accepted natural generation; no uniform boundary-work assumption.')
        report['collector_closure']=collector_closure(run/'performance');report['completion_observer_qualified']=True
        if seconds==600:
            report['sustained600_performance_passed']=report['prefill_only_MFU_lower_pct']>50
            report['full_quality_qualified']=report['quality_admission']['full_quality_qualified']
            report['sustained_50pct_qualified']=report['sustained600_performance_passed'] and report['full_quality_qualified']
    except (AssertionError,ValueError,KeyError,FileNotFoundError) as error:
        report['audit_failure']=type(error).__name__+': '+str(error)
    report['scope']=('Provisional fixed600s near32K performance diagnostic; conservative prompt-only useful MFU includes waits and excludes decode/head. All ten minute windows and exact-six-board DRAM/PCIe/power required. Full1501/all1458 quality remains required for final success.' if seconds==600 else
        'Bounded12s actual-GPU completion observation proof only; no full1501 or sustained600 qualification. All partial/failed attempts preserved.')
    save(HERE/(stem+'_closed_audit_v1.json'),report)
    retain=runpy.run_path(str(HERE.parents[1]/'adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    destination=HERE.parent/(stem+'_v1');retain(job,destination/'queue');retain(run,destination/'run')
    print(json.dumps({k:report.get(k) for k in ('closed','responses','completion_observer_qualified','audit_failure','prefill_only_MFU_lower_pct','sustained600_performance_passed','full_quality_qualified')}))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seconds',type=int,choices=(12,600),default=12)
    audit(parser.parse_args().seconds)
