"""Close the fixed-work decode trace; retain partial captures and failed gates."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import runpy
import sqlite3

from prepare_partition import ROOT,HERE,sha,save
from audit_partition import collector_closure,peak
from inference_adk_request_screen import matched
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards,hardware
from inference_adk_qat_profile_readout import group,union_us


def inventory(path):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as connection:
        tables={r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        selected=('CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_MEMCPY','NVTX_EVENTS','TARGET_INFO_GPU','TARGET_INFO_CUDA_DEVICE','TARGET_INFO_SESSION_START_TIME','EXPORT_META_DATA')
        schema={name:dict(columns=[r[1] for r in connection.execute('PRAGMA table_info('+name+')')],rows=connection.execute('SELECT count(*) FROM '+name).fetchone()[0]) for name in selected if name in tables}
        strings=dict(connection.execute('SELECT id,value FROM StringIds'));kernels=defaultdict(list)
        for start,end,device,name in connection.execute('SELECT start,end,deviceId,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL'):
            kernels[device].append((start,end,strings[name]))
        devices={}
        for device,rows in sorted(kernels.items()):
            begin=min(a for a,b,n in rows);end=max(b for a,b,n in rows);categories=defaultdict(list);names=Counter();calls=Counter()
            for a,b,name in rows:
                category='NCCL' if 'nccl' in name.lower() else group(name)
                categories[category].append((a,b));names[name]+=b-a;calls[name]+=1
            all_intervals=[(a,b) for a,b,n in rows];nccl=categories.get('NCCL',[]);other=[(a,b) for a,b,n in rows if 'nccl' not in n.lower()]
            total=union_us(all_intervals);communication=union_us(nccl);non_nccl=union_us(other)
            devices[str(device)]=dict(kernel_events=len(rows),first_kernel_ns=begin,last_kernel_ns=end,span_ms=(end-begin)/1e6,kernel_union_ms=total/1e6,
                NCCL_union_ms=communication/1e6,non_NCCL_union_ms=non_nccl/1e6,NCCL_non_NCCL_overlap_ms=(communication+non_nccl-total)/1e6,
                summed_category_ms={k:sum(b-a for a,b in v)/1e6 for k,v in categories.items()},
                top_kernels=[dict(name=name,calls=calls[name],summed_ms=value/1e6) for name,value in names.most_common(12)])
        nvtx=[]
        if 'NVTX_EVENTS' in tables:
            columns=set(schema['NVTX_EVENTS']['columns'])
            if {'text','textId'}<=columns:
                texts=Counter(text if text is not None else strings.get(identifier,'') for text,identifier in connection.execute('SELECT text,textId FROM NVTX_EVENTS'))
                nvtx=[dict(text=text,count=count) for text,count in texts.most_common(80)]
    return dict(schema=schema,per_device=devices,NVTX_text_counts=nvtx,
        scope='Initial trace inventory. Kernel interval unions handle overlap; summed categories can overlap and NCCL may spin. Non-NCCL kernels are not a useful-FLOP measure. Capture bounds, decode-only coverage and causal critical paths still require actual event/annotation inspection.')


def evaluate(run,spec):
    folder=run/'request_pipeline_screen';read=lambda p:[json.loads(line) for line in p.read_text().splitlines()]
    requests=read(folder/'requests.jsonl');responses=read(folder/'responses.jsonl');key=lambda r:(r['phase'],r['warmup'],r['session'],r['turn'])
    expected={(phase,False,i,t) for phase in ('native_before','isolated6','native_after') for i in range(6) for t in range(3)}|{(phase,True,0,0) for phase in ('native_before','isolated6','native_after')}
    assert len(requests)==len(responses)==57 and {key(r) for r in requests}=={key(r) for r in responses}==expected
    replies={key(r):r for r in responses};data=json.loads(Path(spec['data']).read_text());phases={}
    for request in requests:
        prompt=data['sessions'][request['session']]['turns'][request['turn']]['prompt_token_ids']
        assert request['payload']==dict(model=spec['overrides']['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=128,min_tokens=128,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
        row=replies[key(request)];reply=row['reply'];assert len(reply['choices'])==1
        choice=reply['choices'][0];usage=reply['usage'];assert choice['index']==0 and len(choice['token_ids'])==usage['completion_tokens']==128
        assert usage['prompt_tokens']==len(prompt) and usage['prompt_tokens_details']['cached_tokens']==0 and matched([row],[row])
        assert len(choice['logprobs']['top_logprobs'])==128 and all(len(v)==5 for v in choice['logprobs']['top_logprobs'])
    for phase in ('native_before','isolated6','native_after'):
        rows=[replies[phase,False,i,t] for i in range(6) for t in range(3)];phases[phase]=rows
        interval=json.loads((folder/(phase+'.json')).read_text());start,end=interval['start_monotonic'],interval['end_monotonic']
        assert all(start<=r['before_ns']/1e9<r['after_ns']/1e9<=end for r in rows)
        assert peak(rows)==(6 if phase=='isolated6' else 1)
    checks={phase:matched(phases['native_before'],phases[phase]) and all(a['reply']['choices'][0][k]==b['reply']['choices'][0][k] for a,b in zip(phases['native_before'],phases[phase],strict=True) for k in ('text','finish_reason')) for phase in ('isolated6','native_after')}
    assert all(checks.values())
    metrics=list(folder.glob('*.metrics.json'));assert len(metrics)==6
    for path in metrics:
        value=json.loads(path.read_text());parsed=parse_metrics(value['raw']);assert parsed==value['metrics']
        counts=[v for k,v in parsed.items() if k.startswith('vllm:num_preemptions_total{')];assert counts and all(v==0 for v in counts)
    steps=read(run/'request_pipeline_steps.jsonl')
    for phase in phases:
        useful=[r for r in steps if r['phase']==phase and r['total_tokens']];assert useful
        assert all(r['isolated']==(phase=='isolated6') and r['pipeline_batches']==7 and len(r['scheduled'])==1 and 0<r['total_tokens']<=2048 for r in useful)
    control=json.loads((run/'cuda_trace/control.json').read_text());events=control['events']
    assert control['profiler']==dict(profiler='cuda',delay_iterations=256,max_iterations=32,ignore_frontend=True)
    assert [r['action'] for r in events]==['start_profile','stop_profile'] and events[0]['candidate_calls']==2
    first=min(r['before_ns'] for r in phases['isolated6']);first_finished=min(r['after_ns'] for r in phases['isolated6']);last=max(r['after_ns'] for r in phases['isolated6'])
    # CapturePost starts profiling inside the first measured request's outer
    # interval, before forwarding its HTTP payload. Other callers wait its lock.
    assert first<=events[0]['before_ns']<=events[0]['after_ns']<=first_finished<=last<=events[1]['before_ns']<=events[1]['after_ns']
    power={};counters={}
    for phase in phases:
        interval=json.loads((folder/(phase+'.json')).read_text());start,end=interval['start_monotonic'],interval['end_monotonic']
        power[phase]=boards(run/'performance/boards.csv',start,end,spec['serving_gpu_uuids']);counters[phase]=hardware(run/'performance',start,end,spec['serving_gpu_uuids'])
        assert power[phase]['min_power_coverage']>=.995 and counters[phase]['all_six_DRAM_PCIe_coverage_passed']
    databases=list((run/'cuda_trace').glob('decode*.sqlite'));reports=list((run/'cuda_trace').glob('decode*.nsys-rep'));assert len(databases)==len(reports)==1
    trace=inventory(databases[0]);assert set(trace['per_device'])==set(map(str,range(6)))
    return dict(frozen_checks=checks,observed_responses=57,request_contract_verified=True,actual_scheduler_contract_verified=True,profile_control=control,
        collector_closure=collector_closure(run/'performance'),power_energy=power,hardware=counters,trace_inventory=trace,
        trace_files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in (*databases,*reports)])


def audit():
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-isolated-decode-trace-20261018-v1'
    if not (job/'receipt.json').exists():print(json.dumps(dict(closed=False,pending=True)));return
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text());path=HERE/'decode_trace_spec_v1.json';spec=json.loads(path.read_text())
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    assert sha(path)==manifest['source_sha256'][str(path)]
    location=job/'worker/campaign_location.json';run=Path(json.loads(location.read_text())['directory']) if location.exists() else None
    if run is None:
        candidates=list((Path(spec['prepared'])/'runs').glob('*')) if (Path(spec['prepared'])/'runs').exists() else []
        assert len(candidates)<=1;run=candidates[0] if candidates else None
    report=dict(closed=True,receipt=receipt,trace_screen_passed=False,source_archives_verified=True,full_quality_qualified=False,sustained_50pct_qualified=False,source_sha256={str(Path(__file__).resolve()):sha(Path(__file__).resolve())})
    try:
        if receipt['exit_code']==0 and run is not None:report.update(evaluate(run,spec));report['trace_screen_passed']=True
        else:report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-20:])
    except (AssertionError,KeyError,ValueError,sqlite3.DatabaseError) as error:
        import traceback
        report['audit_error']=traceback.format_exc()
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain'];destination=HERE.parent/'decode_trace_v1'
    retain(job,destination/'queue')
    if run is not None:retain(run,destination/'run')
    save(HERE/'decode_trace_closed_audit_v1.json',report);print(json.dumps(dict(closed=True,trace_screen_passed=report['trace_screen_passed'],audit_error=report.get('audit_error'))))


if __name__=='__main__':audit()
