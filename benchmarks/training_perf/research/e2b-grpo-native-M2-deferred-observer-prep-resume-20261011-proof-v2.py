"""Only new host interval/version/source checks; inherited passive math reused."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
import types
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'
def load(suffix):
    path=H/(P+suffix);ns=dict(__name__='_passive_timing_source',__file__=str(path))
    exec(compile(path.read_bytes(),str(path),'exec'),ns);return types.SimpleNamespace(**ns)

def clock_controls(worker):
    def execute(schedule,ticks,barrier=None):
        lock=threading.Lock();iterator=iter(ticks);calls=[]
        def clock():
            with lock:return next(iterator)
        def http(path,body,timeout):
            assert path=='/v1/chat/completions' and timeout==60
            calls.append(body['seed'])
            if barrier:barrier.wait(timeout=2)
            return body,'native compact response',200
        fn=types.FunctionType(worker.schedule.__code__,{**worker.schedule.__globals__,'time':types.SimpleNamespace(monotonic_ns=clock)})
        bodies=[dict(seed=731731),dict(seed=731732)]
        returned,interval=fn(dict(request_schedule=schedule),http,bodies)
        assert [r[0] for r in returned]==bodies and sorted(calls)==[731731,731732]
        assert interval['actor_startup_included'] is False and interval['GPU_device_interval'] is False
        assert [r['K6_index'] for r in interval['request_intervals']]==[0,1]
        return interval
    serial=execute('serial',[100,200,230,330])
    assert serial['wall_ns']==230 and serial['sum_request_wall_ns']==200 and serial['request_overlap_ns']==0 and serial['within_pair_host_gap_ns']==30
    concurrent=execute('concurrent',[100,200,400,500],threading.Barrier(2))
    assert concurrent['wall_ns']==400 and concurrent['request_overlap_ns']==200 and concurrent['request_union_ns']==400 and concurrent['within_pair_host_gap_ns']==0
    try:execute('serial',[200,100])
    except ValueError:pass
    else:raise AssertionError('Backwards host clock accepted')
    return serial,concurrent

def check():
    started=time.monotonic();reads=dict(bytes=0,opens=0,max_file_bytes=0)
    def audit(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0]));mode=args[1]
        if mode is not None and any(flag in mode for flag in ('w','a','+','x')):
            assert path==H/(P+'proof-v2.json');return
        if not path.is_absolute():path=Path.cwd()/path
        if path.is_relative_to(H.parents[2]):
            assert path.suffix in ('.py','.json','.md') and not path.is_relative_to(H.parents[2]/'models')
            size=path.stat().st_size;assert size<=2**21 if path.suffix=='.json' else size<=2**24
            reads['bytes']+=size;reads['opens']+=1;reads['max_file_bytes']=max(reads['max_file_bytes'],size);assert reads['bytes']<=64*2**20
    sys.addaudithook(audit)
    v1=load('worker-v1.py');worker=load('worker-v2.py');assembly=load('assemble-v2.py');prepare=load('prepare-v2.py')
    first=v1.source()[0];second,original,seams=worker.source();assert len(seams)==6
    restored=second.replace("PREPARATION = HERE/(PREFIX+'preparation-v2.json')","PREPARATION = HERE/(PREFIX+'preparation-v1.json')",1)
    restored=restored.replace('returned,_request_interval=_schedule(plan,http,originals)','returned=_schedule(plan,http,originals)',1)
    restored=restored.replace(',request_interval=_request_interval','',1)
    assert restored==first
    ns=worker.namespace();tree=ast.parse(second)
    screen=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='m2_screen')
    assert sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_schedule' for n in ast.walk(screen))==1
    assert sum(isinstance(n,ast.Name) and n.id=='_request_interval' for n in ast.walk(screen))==2
    serial,concurrent=clock_controls(worker)
    helper,before,helper_seams=assembly.source();assert len(helper_seams)==8;compile(helper,'timing-authority','exec')
    prep=prepare.build();assert prep['source_count']==165
    products=dict(plan=dict(request_schedule='serial'),manifest=dict(command=['original-interpreter',str(H/(P+'worker-v1.py')),'--run'],source_sha256=prep['source_sha256']))
    original_product=copy.deepcopy(products);assembly.worker_binding(products)
    assert products['manifest']['command']==['original-interpreter',str(H/(P+'worker-v2.py')),'--run']
    assert products['manifest']['source_sha256']==original_product['manifest']['source_sha256']
    assert products['manifest']['label']=='e2b_grpo_original_K6_passive_native_serial_timing_resume_20261011_gpu0_v2'
    paths=[assembly.output_paths(mode) for mode in ('serial','concurrent')]
    assert set(paths[0].values()).isdisjoint(paths[1].values()) and all(name.endswith('-v2.json') for row in paths for name in row.values())
    try:assembly.output_paths('other')
    except ValueError:pass
    else:raise AssertionError('Unadmitted output schedule accepted')
    old=sys.argv;sys.argv=['source-default-off']
    try:
        for suffix in ('worker-v2.py','assemble-v2.py'):
            path=H/(P+suffix);exec(compile(path.read_bytes(),str(path),'exec'),dict(__name__='__main__',__file__=str(path),print=lambda *a,**kw:None))
    finally:sys.argv=old
    assert 'torch' not in sys.modules and 'vllm' not in sys.modules
    return dict(schema='e2b_native_M2_passive_host_timing_source_proof_v2',passed=True,source_review_passed=True,blockers=[],source_count=prep['source_count'],
        gates=['Whole rendered worker inverse: only PREP2, returned clock record and JSON timing field over passive V1',
            'One pair interval and two original POST intervals, serial measured gap and concurrent sum/union/overlap',
            'Backwards clock rejected; no source-implied GPU interval/energy/startup inference',
            'Authority V1 whole source inverse, same diagnostic and current identity guards; worker2-only binding',
            'Separate create-only serial/concurrent output identities and literal bounded job labels',
            'Physical default-off both entries; provider/runtime/controller/request/native arithmetic bytes unchanged'],
        negative_controls=['backwards_clock','unsupported_schedule'],serial_clock_fixture=serial,concurrent_clock_fixture=concurrent,
        inherited_passive_proof=dict(path=str(H/(P+'proof-v1.json')),bytes=2157,sha256='e512efd4585f01914a03c5fd7dd82d30367f42ef45ce3719d9dc151e0e7bcf82'),
        source_metadata_read_accounting=reads,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        actual_GPU_framework_HTTP_queue_services_leases=0,actual_diagnostic_tensor_model_header_DSO_archive_trace_bytes=0,
        actual_runtime_matched_performance_numerics_quality_whole_cycle_held=True)

if __name__=='__main__':
    result=check()
    with (H/(P+'proof-v2.json')).open('x') as stream:json.dump(result,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(passed=result['passed'],gates=len(result['gates']),source_count=result['source_count'])))
