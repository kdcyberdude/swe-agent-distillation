"""Bounded closed CPU profile readout; missing trace stays unknown."""
import argparse,collections,hashlib,json,os,resource,time
from datetime import datetime,timezone
from pathlib import Path
H=Path(__file__).resolve().parent
B=H.parents[1]/'results/training_perf'
LABEL='baseline32k-unsloth-E2B-GRPO32K-sharded-v9'
OUT=H/'baseline32k-unsloth-E2B-generation-profiletrace-readout-v9.json'
def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def stats(values):
    if not values:return None
    values=sorted(values)
    return dict(count=len(values),minimum=values[0],median=(values[(len(values)-1)//2]+values[len(values)//2])/2,maximum=values[-1],sum=sum(values))
def union(intervals):
    total=0;end=None
    for left,right in sorted(intervals):
        if end is None or left>end:total+=right-left;end=right
        elif right>end:total+=right-end;end=right
    return total

def run():
    assert os.sched_getaffinity(0)=={44} and not OUT.exists()
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20));began=time.monotonic()
    cost=dict(CPU=44,RAM_hard_MiB=1536,CPU_parse_seconds_limit=30,trace_full_JSON_parse_limit_bytes=32*2**20,decision='Attribute native generation diagnostics only; no trace means CUDA/kernel/wire/compile event intervals unknown',tensor_payload_framework_GPU_Docker_AP_queue_Git_calls=0)
    reference=B/LABEL/'reference.json';r=json.loads(reference.read_text());assert r['closed']
    closed=H/'baseline32k-unsloth-E2B-parallel-readout-v9.json';joined=json.loads(closed.read_text());assert joined['actual_outcome']['worker_passed'] is False
    profile=r['generation_profile'];calls=profile['calls'];trace=reference.parent/'generation-first-training.trace.json'
    shaped=[dict(index=i,input_shapes=call['input_shapes'],host_ns=[call['start_ns'],call['end_ns']],host_duration_ms=(call['end_ns']-call['start_ns'])/1e6,phase='prefill_input' if call['input_shapes'].get('inputs_embeds',[0,0])[1]>1 else 'one_query_decode_input') for i,call in enumerate(calls)]
    gaps=[(right['start_ns']-left['end_ns'])/1e6 for left,right in zip(calls,calls[1:])]
    trace_pin=None;GPU=None;CPU=None;transfers=None;compilation=None;unknown='No trace exported because profiler restoration assertion interrupted export; no CUDA/kernel/copy/compile attribution can be inferred from Python call durations.'
    if trace.exists():
        trace_pin=pin(trace)
        if trace_pin['bytes']<=cost['trace_full_JSON_parse_limit_bytes']:
            data=json.loads(trace.read_text());events=[e for e in data.get('traceEvents',[]) if e.get('ph')=='X' and isinstance(e.get('ts'),(int,float)) and isinstance(e.get('dur'),(int,float))]
            def intervals(rows):return [(e['ts'],e['ts']+e['dur']) for e in rows]
            kernels=[e for e in events if e.get('cat')=='kernel'];CPUevents=[e for e in events if e.get('cat') in ('cpu_op','user_annotation')]
            GPU=dict(count=len(kernels),interval_union_us=union(intervals(kernels)),duration_sum_us=sum(e['dur'] for e in kernels),per_device={str(d):dict(count=len(rows),interval_union_us=union(intervals(rows))) for d in sorted({e.get('args',{}).get('device') for e in kernels},key=str) for rows in [[e for e in kernels if e.get('args',{}).get('device')==d]]},scope='Captured kernels only; total union versus duration sum distinguishes overlapping events. No usefulMFU or unsampled duration extrapolation.')
            CPU=dict(count=len(CPUevents),interval_union_us=union(intervals(CPUevents)),duration_sum_us=sum(e['dur'] for e in CPUevents),scope='Nested CPU operator/annotation durations overlap; no summation as jobtime.')
            copies=[e for e in events if 'memcpy' in e.get('cat','').lower() or 'memcpy' in e.get('name','').lower()]
            transfers=[dict(name=e.get('name'),cat=e.get('cat'),ts=e['ts'],dur=e['dur'],args=e.get('args')) for e in copies]
            compiler=[e for e in events if any(word in e.get('name','').lower() for word in ('compile','dynamo','inductor'))]
            compilation=dict(count=len(compiler),interval_union_us=union(intervals(compiler)),names=collections.Counter(e['name'] for e in compiler))
            unknown='Captured trace event scopes only; completion/source-stream joins and physicalwire path remain unqualified.'
    assert time.monotonic()-began<cost['CPU_parse_seconds_limit']
    report=dict(schema='baseline32k_unsloth_E2B_generation_profiletrace_readout_v9',created_UTC=datetime.now(timezone.utc).isoformat(),status='NO_TRACE_RESTORATION_FAILURE' if not trace.exists() else 'TRACE_DIAGNOSTIC_ONLY',predeclared_CPU_cost=cost,evidence=dict(reference=pin(reference),closed_join=pin(closed),trace=trace_pin),host_native_inner_returns=shaped,host_return_count=len(shaped),host_interval_ms=stats([x['host_duration_ms'] for x in shaped]),host_first_prefill_ms=shaped[0]['host_duration_ms'],host_first_decode_ms=shaped[1]['host_duration_ms'],host_subsequent_decode_ms=stats([x['host_duration_ms'] for x in shaped[2:]]),adjacent_host_call_gaps_ms=stats(gaps),subsequent_decode_gaps_ms=stats(gaps[2:]),captured_host_span_ms=(calls[-1]['end_ns']-calls[0]['start_ns'])/1e6,CPU_operator_intervals=CPU,GPU_kernel_intervals=GPU,transfers=transfers,compile_events=compilation,attribution_limit=unknown,cache_metadata=dict(classes=sorted({x['cache_class'] for x in calls}),first_layer_class_counts=collections.Counter(calls[0]['cache_layer_classes']),all_offloading_false=all(x['offloading'] is False for x in calls),scope='Actual class/Python shape metadata; no KVvalues/layout/storagebandwidth or cachecorrectness qualification.'),failure=dict(error=r.get('error'),traceback=r.get('traceback'),native_inner_call32_returned_before_helper_exception=True,whole_generation_returned=False,actual_global_step=r.get('actual_global_step'),genuine_updates=r.get('verified_genuine_GRPO_updates')),next='Shared-helper source-only repair must preserve temporary RL generation clone wrapper ownership, stop/restore only innerforward during capture, and defer outer generate restoration until clonecontext finally. Validate actual context lifecycle onCPU before rootboundedretry.',qualification=dict(completecycle=False,MFU=None,wire_bandwidth=None,speedup=None,training_quality=None),seconds=time.monotonic()-began)
    OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(pin(OUT)))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--read',action='store_true')
    if parser.parse_args().read:run()
    else:print('{"default_off":true,"framework_GPU_Docker_calls":0}')
