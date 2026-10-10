"""Tiny trace/control fixture only; no captured actor data is read."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

H=Path(__file__).resolve().parent
PREFIX='e2b-grpo-native-graph-profile-readout-next-resume-20261011-'
READER=H/(PREFIX+'reader-v1.py')

def require(ok,message):
    if not ok:raise ValueError(message)

def event(name,cat,a,d,**args):
    return dict(name=name,cat=cat,ph='X',ts=a,dur=d,pid=1,tid=1,args=args)

def trace_fixture():
    rows=[event('execute_context_0(0)_generation_1(1)','user_annotation',1,9),
          event('execute_context_0(0)_generation_1(1)','user_annotation',20,5),
          event('cudaGraphLaunch','cuda_runtime',1,1,correlation=1),
          event('cudaGraphLaunch','cuda_runtime',6,1,correlation=2),
          event('cudaGraphLaunch','cuda_runtime',21,1,correlation=3),
          event('kernel_A','kernel',2,10,device=0,stream=1,correlation=1),
          event('kernel_B','kernel',7,10,device=0,stream=2,correlation=2),
          event('kernel_A','kernel',22,5,device=0,stream=1,correlation=3),
          event('copy','gpu_memcpy',4,2,device=0,stream=3),
          event('unknown_cpu','cpu_op',3,2)]
    return dict(traceEvents=rows)

def pin(path,raw=None):
    raw=path.read_bytes() if raw is None else raw
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def main():
    start=time.perf_counter();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU44/empty CUDA')
    require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Math1')
    logical=0
    def audit(event,args):
        nonlocal logical
        if event=='import':require(str(args[0]).split('.')[0] not in ('torch','vllm','triton','numpy'),'No framework')
        if event!='open' or isinstance(args[0],int):return
        path=Path(os.fsdecode(args[0]));mode=args[1]
        write=isinstance(mode,str) and any(c in mode for c in ('w','a','x','+')) or args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT)
        if write:
            require(str(path).startswith('/tmp/e2b-native-reader-proof-') or path==H/(PREFIX+'source-proof-v1.json'),'Only own proof/private temporary writes');return
        require('/models/' not in str(path) and '/gpu_queue/jobs/' not in str(path) and not str(path).endswith(('.safetensors','.so')),'No actual actor/model/library/artifact reads')
        if path.is_file():
            size=path.stat().st_size;require(size<=2*2**20 and logical+size<=32*2**20,'Source fixture budget');logical+=size
    sys.addaudithook(audit)
    source=READER.read_bytes();reader=dict(__name__='_native_reader_source_proof',__file__=str(READER))
    exec(compile(source,str(READER),'exec'),reader)
    trace=trace_fixture();report=reader['decode'](trace)
    require(report['captured_device_sum_ns']==27000 and report['captured_device_union_ns']==20000
        and report['captured_device_envelope_idle_ns']==5000 and report['stream_union_ns']=={'1':15000,'2':10000,'3':2000}
        and report['concurrency']=={'peak_simultaneous_intervals':2,'overlap_ge2_ns':7000},'Exact sum/union/concurrency/idle totals')
    require(report['top_GPU_kernels'][0]=={'name':'kernel_A','count':2,'sum_ns':15000}
        and report['GPU_exact_launch_linked_events']==3 and report['GPU_unlinked_events']==1
        and report['model_correlated_GPU_events']==3 and report['model_correlated_GPU_sum_ns']==25000,'Exact causal launch/lane annotations, no CPU duration reassignment')
    require(report['whole_request_or_complete_cycle_ROI'].startswith('UNKNOWN') and report['profile_overhead'].startswith('UNKNOWN'),'ROI/observer/overhead holds')
    negative=[]
    missing=copy.deepcopy(trace)
    for e in missing['traceEvents']:e['args'].pop('correlation',None)
    require(reader['decode'](missing)['model_correlated_GPU_events']==0,'Missing correlation stays unknown');negative.append('missing_correlation_unknown')
    late=copy.deepcopy(trace);late['traceEvents'][2]['ts']=100
    require(reader['decode'](late)['correlation_conflicts']==1 and reader['decode'](late)['model_correlated_GPU_events']==2,'Late launch does not attribute device');negative.append('late_launch_unknown')
    for name,change in [('truncated_device',lambda x:x['traceEvents'][5].update(ph='B')),
                        ('wrong_device',lambda x:x['traceEvents'][5]['args'].update(device=1)),
                        ('missing_stream',lambda x:x['traceEvents'][5]['args'].pop('stream')),
                        ('negative_time',lambda x:x['traceEvents'][5].update(dur=-1)),
                        ('absent_GPU',lambda x:x.update(traceEvents=[]))]:
        bad=copy.deepcopy(trace);change(bad)
        try:reader['decode'](bad)
        except (ValueError,KeyError):negative.append(name)
        else:raise AssertionError(name)
    with tempfile.TemporaryDirectory(prefix='e2b-native-reader-proof-',dir='/tmp') as tmp:
        base=Path(tmp);raw=json.dumps(trace,separators=(',',':')).encode();path=base/'synthetic.pt.trace.json';path.write_bytes(raw)
        ref=pin(path,raw);ref['stat']=reader['identity'](path.stat())
        reads=reader['Reads']();parsed=reader['parse'](reads.read(ref,'raw'),trace=True)
        require(reader['decode'](parsed)==report and reads.raw_opens==1 and reads.bytes['raw']==len(raw),'One raw FD pass/hash/content identity')
        try:reads.read(ref,'raw')
        except ValueError:negative.append('raw_second_read')
        else:raise AssertionError('reread')
        wrong=dict(ref,sha256='0'*64);reads=reader['Reads']()
        try:reads.read(wrong,'raw')
        except ValueError:negative.append('wrong_raw_digest')
        else:raise AssertionError('wrong digest')
        require(reads.raw_opens==1 and reads.bytes['raw']==len(raw),'Failed digest still records actual one-pass cost')
        meta=base/'metadata.json';meta.write_bytes(b'{}');mref=pin(meta,b'{}');reads=reader['Reads']();reads.read(mref)
        require(reads.read(mref)==b'{}' and reads.bytes['metadata']==2,'Cached metadata no reread')
        alias=base/'alias.json';os.link(meta,alias)
        try:reads.read(dict(mref,path=str(alias)))
        except ValueError:negative.append('hardlink_alias')
        else:raise AssertionError('alias')
        sym=base/'symlink.json';sym.symlink_to(meta)
        try:reader['Reads']().read(dict(mref,path=str(sym)))
        except ValueError:negative.append('symlink_alias')
        else:raise AssertionError('symlink')
        changed=dict(ref,stat=ref['stat'][:]);changed['stat'][1]+=1
        try:reader['Reads']().read(changed,'raw')
        except ValueError:negative.append('wrong_stat_before_open')
        else:raise AssertionError('stat')
        oversized=base/'oversized.json'
        with oversized.open('wb') as f:f.truncate(reader['LIMITS']['single_metadata_bytes']+1)
        reads=reader['Reads']()
        try:reads.read(dict(path=str(oversized),bytes=oversized.stat().st_size,sha256='0'*64))
        except ValueError:negative.append('size_cap_before_open')
        else:raise AssertionError('size')
        require(reads.bytes=={} and not reads.records,'Oversized pre-read rejection')
    old=sys.argv;sys.argv=[str(READER)]
    try:exec(compile(source,str(READER),'exec'),dict(__name__='__main__',__file__=str(READER)))
    finally:sys.argv=old
    require(not any(k in sys.modules for k in ('torch','vllm','triton','numpy')),'No framework loaded')
    out=H/(PREFIX+'source-proof-v1.json');value=dict(schema='e2b_native_graph_profile_reader_source_proof_v1',source_preparation_passed=True,
        gates=8,negative_controls=negative,reader=pin(READER,source),synthetic_exact_trace_totals=report,
        actual_raw_job_archive_model_tensor_header_DSO_framework_GPU_service_lease_reads=0,
        actual_native_metadata_guards='Unchanged selected native validators reused; not executed against actual forthcoming data here',
        CPU44_cost=dict(source_fixture_read_bytes=logical,wall_seconds=time.perf_counter()-start,max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,RAM_limit_bytes=2**30))
    with out.open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print(json.dumps(pin(out)))

if __name__=='__main__':main()
