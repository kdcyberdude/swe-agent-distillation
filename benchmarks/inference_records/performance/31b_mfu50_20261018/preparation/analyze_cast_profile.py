"""Attribute current native prefill/decode projections using process-safe API joins."""
from collections import Counter,defaultdict
import csv
import io
import json
from pathlib import Path
import sqlite3

from prepare_partition import HERE,sha,save
from inference_adk_qat_profile_readout import union_us
from inference_adk_readout_10m import weighted


def analyze():
    proof=HERE/'cast_decode_profile_closed_audit_v1.json';audit=json.loads(proof.read_text());assert audit['current_policy_trace_qualified']
    specpath=HERE/'cast_decode_profile_spec_v1.json';spec=json.loads(specpath.read_text());run=Path(audit['run'])
    database=Path(audit['trace_files'][0]['path']);assert sha(database)==audit['trace_files'][0]['sha256']
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as c:
        strings=dict(c.execute('SELECT id,value FROM StringIds'));contexts=defaultdict(list)
        for a,b,tid,text,si in c.execute('SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS'):
            text=text or strings.get(si,'')
            if text.startswith('execute_context'):
                assert text in ('execute_context_1(1024)_generation_0(0)','execute_context_0(0)_generation_1(1)')
                contexts[tid].append((a,b,text))
        assert len(contexts)==6
        assert all(Counter(text for a,b,text in rows)=={
            'execute_context_1(1024)_generation_0(0)':5,'execute_context_0(0)_generation_1(1)':27} for rows in contexts.values())
        api=defaultdict(list)
        for a,b,tid,corr in c.execute('SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME'):
            api[tid//2**24,corr].append((a,b,tid))
        kernels=c.execute('SELECT deviceId,start,end,globalPid,correlationId,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
        epoch,origin=c.execute('SELECT utcEpochNs,systemClockNs FROM TARGET_INFO_SESSION_START_TIME').fetchone()
    mapped=defaultdict(list);unmapped=defaultdict(list);nccl=defaultdict(list);allkernels=defaultdict(list)
    for gpu,a,b,pid,corr,name in kernels:
        name=strings[name];category='Marlin' if name.startswith('void marlin::Marlin<') else 'attention' if name=='kernel_unified_attention' else 'headGEMV' if 'gemvx::kernel' in name else 'NCCL' if 'nccl' in name.lower() else 'other'
        allkernels[gpu].append((a,b,category))
        if category=='NCCL':nccl[gpu].append((a,b))
        matches=[text for ra,rb,tid in api.get((pid//2**24,corr),[]) for na,nb,text in contexts.get(tid,[]) if na<=ra and rb<=nb]
        if len(matches)==1:
            phase='prefill' if matches[0]=='execute_context_1(1024)_generation_0(0)' else 'decode'
            mapped[gpu,phase].append((a,b,category))
        else:unmapped[gpu].append((a,b,category,len(matches)))
    begin=min(r[1] for r in kernels);end=max(r[2] for r in kernels);a,b=(origin+begin)/1e9,(origin+end)/1e9
    windowpath=run/'performance/window.json';window=json.loads(windowpath.read_text())
    offsets={k:(epoch-origin)-(window[k]['realtime_ns']-window[k]['monotonic_ns']) for k in ('start_clocks','cleanup_before')}
    assert all(abs(v)<100000 for v in offsets.values())
    stepspath=run/'request_pipeline_steps.jsonl';steps=[json.loads(l) for l in stepspath.read_text().splitlines()]
    nearby=[r for r in steps if origin+begin-50000000<=r['monotonic_ns']<=origin+end+50000000]
    assert len(nearby)==32 and Counter(r['total_tokens'] for r in nearby)=={1:27,1024:5}
    assert all(r['phase']=='isolated6' and r['isolated'] and len(r['scheduled'])==1 and r['running']==6 and r['pipeline_batches']==7 for r in nearby)
    rows=[];unattributed={}
    for gpu,layers in enumerate(spec['pp_layer_partition']):
        for phase,count in (('prefill',5),('decode',27)):
            events=mapped[gpu,phase];counts=Counter(cat for x,y,cat in events)
            assert counts['Marlin']==count*layers*4 and counts['attention']==count*layers
            marlin=[(x,y) for x,y,cat in events if cat=='Marlin'];comm=nccl[gpu]
            overlap=union_us(marlin)+union_us(comm)-union_us(marlin+comm)
            rows.append(dict(gpu=gpu,layers=layers,phase=phase,complete_layer_passes=count,
                Marlin_ms_per_pass=sum(y-x for x,y in marlin)/count/1e6,
                attention_ms_per_pass=sum(y-x for x,y,cat in events if cat=='attention')/count/1e6,
                other_context_kernel_ms_per_pass=sum(y-x for x,y,cat in events if cat not in ('attention','Marlin','NCCL'))/count/1e6,
                Marlin_interval_union_overlapped_by_NCCL_fraction=overlap/union_us(marlin)))
        heads=[y-x for x,y,cat in allkernels[gpu] if cat=='headGEMV'];assert len(heads)==(32 if gpu==5 else 0)
        unattributed[str(gpu)]=dict(kernel_counts=dict(Counter(cat for x,y,cat,n in unmapped[gpu])),
            head_calls=len(heads),mean_head_call_ms=sum(heads)/len(heads)/1e6 if heads else None,
            head_scope='Head calls are outside execute_context ranges; no prefill/decode split is fabricated.')
    with (run/'performance/boards.csv').open() as f:raw=list(csv.DictReader(f))
    clocks={str(gpu):{field:weighted([(float(r['monotonic_seconds']),float(r[field])) for r in raw if r['uuid']==uuid],a,b,max_gap=1)
        for field in ('sm_clock_mhz','memory_clock_mhz','temperature_c')} for gpu,uuid in enumerate(spec['serving_gpu_uuids'])}
    csvpath=HERE.parent/'cast_profile_phase_costs_v1.csv';stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    if csvpath.exists():assert csvpath.read_text()==stream.getvalue()
    else:csvpath.write_text(stream.getvalue())
    report=dict(current_profile_phase_attribution_qualified=True,decode_only_capture=False,prefill_steps_per_rank=5,decode_steps_per_rank=27,
        clock_alignment_errors_ns=offsets,global_kernel_span_ms=(end-begin)/1e6,phase_costs=rows,unattributed_kernels=unattributed,
        observed_capture_clock_temperature=clocks,
        mapping='Join CUDA kernels to runtime APIs by serialized process identity AND correlationId, then require a single containing execute_context range on the launch thread. CUDA graph nodes retain that API join. All projection and attention counts match5prefill/27decode complete layer passes on each actual partition; other unmatched kernels remain unassigned.',
        installed_annotation_semantics=dict(file='vllm/v1/worker/gpu_worker.py',sha256='6994436e4547c0996ab555b3e814e8ccea26b650dfc1b378b97d640745309347',
            fields='num_ctx_requests, num_ctx_tokens, num_generation_requests, num_generation_tokens',independently_matched_scheduler_query_counts={1:27,1024:5}),
        official_schema_reference='https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html',
        interpretation='Decode projection calls remain more expensive per layer on4090. GPU5 also performs the native vocabulary head, averaging1.77ms per captured head call. Prefill Marlin duration differs substantially between the5090 stages despite equal layer counts; clocks and NCCL overlap are retained for diagnosis. Temporal overlap does not identify causal contention, NCCL time is not pure transfer time, and a local summed kernel duration is not a whole-pipeline critical path.',
        decision='Keep native weight reuse/MTP and prefill operation efficiency as distinct hypotheses. Establish a matched operation/whole-model result before claiming a gain. This mixed capture needs no repeated GPU trace to use its fully joined projection/attention evidence.',
        sustained_MFU_qualified=False,performance_gain_qualified=False,full_quality_qualified=False,
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),proof,specpath,database,windowpath,stepspath,csvpath)})
    save(HERE/'cast_profile_phase_analysis_v1.json',report)
    print(json.dumps(dict(phase_attribution_qualified=True,phase_costs=rows,head_mean_ms=unattributed['5']['mean_head_call_ms'])))


if __name__=='__main__':analyze()
