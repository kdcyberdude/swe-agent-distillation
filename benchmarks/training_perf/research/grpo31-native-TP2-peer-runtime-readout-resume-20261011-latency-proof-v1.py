"""Pure-stdlib focused proof; no native/framework import or actual runtime reads."""
import ast, contextlib, copy, hashlib, io, json, math, resource, runpy, sys, time
from pathlib import Path
from types import SimpleNamespace
H=Path(__file__).resolve().parent
P='grpo31-native-TP2-peer-runtime-readout-resume-20261011-'

def require(ok,msg):
    if not ok:raise ValueError(msg)

def ref(p):
    raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def reject(call):
    try:call()
    except (ValueError,KeyError,TypeError):return
    raise AssertionError('Negative did not reject')

def load():
    p=H/(P+'latency-worker-v1.py')
    return runpy.run_path(str(p),run_name='strict_source_fixture')

def timing(ns):
    log=[];trace=[];state={};events=[]
    class Event:
        def __init__(self,enable_timing):require(enable_timing is True,'Timing enabled');events.append(self)
        def record(self,consumer):log.append('event_record')
        def synchronize(self):log.append('end_complete')
        def elapsed_time(self,end):require(log[-1]=='end_complete','Completed event');return 2.0
    consumer=SimpleNamespace(synchronize=lambda:log.append('input_ready'))
    group=SimpleNamespace(cpu_group='strict_peer_metadata')
    def barrier(group):require(group=='strict_peer_metadata','Actual peer group');log.append('peer_ready')
    def fill(epoch):state['epoch']=epoch;log.append(('fill',epoch))
    def call():log.append('native_collective');trace.append('CUSTOM');return 'native_output'
    graph=SimpleNamespace(replay=lambda:log.append('graph_replay'))
    def check(output,epoch):
        require(output in ('native_output','graph_output') and state['epoch']==epoch,'Same input epoch/output')
        if 18<=epoch<48 or epoch>=58:require(log[-1]=='end_complete','Reference after end event')
        log.append(('check',epoch))
    clock=ns['time'];old=clock.monotonic;clock.monotonic=lambda:0
    try:
        result=ns['measure_latency'](SimpleNamespace(cuda=SimpleNamespace(Event=Event)),SimpleNamespace(barrier=barrier),group,fill,check,call,graph,'graph_output',consumer,trace,1)
        reject(lambda:ns['measure_latency'](None,None,None,None,None,None,None,None,None,None,-1))
    finally:clock.monotonic=old
    require(result['eager']==result['graph']==[2.0]*30 and len(events)==120,'10 warmups +30 intervals per mode')
    require([x[1] for x in log if isinstance(x,tuple) and x[0]=='fill']==list(range(8,88)),'80 changing input epochs')
    require(log.count('native_collective')==log.count('graph_replay')==40,'Matched actual call/replay counts')
    for index,entry in enumerate(log):
        if entry=='event_record' and log[index-1]=='peer_ready':require(log[index-2]=='input_ready','GPU and peer ready before start')
    return dict(warmup=10,timed=30,eager_calls=40,graph_calls=40,event_objects=120,changing_epochs=80,deadline_rejection=True)

def ranks(ns):
    left=[];right=[]
    for dtype in ('torch.bfloat16','torch.float32'):
      for rows in (1,2,1024):
        for arm in ('native','nccl_control')+(() if rows==1024 else ('ipc_custom_control',)):
            backend='PYNCCL' if arm=='nccl_control' or rows==1024 else 'CUSTOM'
            a=dict(dtype=dtype,shape=[rows,5376],arm=arm,eager_backends=[backend]*4,captured_backend=backend,latency_gpu_event_ms=dict(eager=[1.0]*30,graph=[1.5]*30))
            b=copy.deepcopy(a);b['latency_gpu_event_ms']=dict(eager=[2.0]*30,graph=[3.0]*30)
            left.append(a);right.append(b)
    result=ns['rank_max_summary']([left,right])
    require(len(result)==16 and all(x['eager']['median_rank_max_ms']==2 and x['graph']['median_rank_max_ms']==3 and x['eager']['hypothetical_120_same_shape_row_collectives_ms']==240 for x in result),'Corresponding independent-rank duration max')
    negatives=0
    for mutation in ('short_rows','duplicate','shape','backend','short_samples','nan','negative','integer'):
        pair=copy.deepcopy([left,right])
        if mutation=='short_rows':pair[1].pop()
        elif mutation=='duplicate':pair[0][1]=copy.deepcopy(pair[0][0]);pair[1][1]=copy.deepcopy(pair[1][0])
        elif mutation=='shape':pair[1][0]['shape']=[2,5376]
        elif mutation=='backend':pair[1][0]['captured_backend']='PYNCCL'
        elif mutation=='short_samples':pair[1][0]['latency_gpu_event_ms']['eager'].pop()
        else:pair[1][0]['latency_gpu_event_ms']['eager'][0]={'nan':float('nan'),'negative':-1.0,'integer':1}[mutation]
        reject(lambda:ns['rank_max_summary'](pair));negatives+=1
    # Largest fixed ledger stays below the inherited create-only 256 KiB report cap.
    size=len(json.dumps(dict(records=left,rank_max_latency=result),indent=2).encode())
    require(size<256*1024,'Bounded timing report schema')
    return dict(cases=16,negatives=negatives,fixed_schema_example_bytes=size)

def check():
    started=time.monotonic();ns=load()
    require(ns['_inverse']==ns['_original'],'Exact entire prior-worker inverse')
    old={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(ns['_original']).body if isinstance(n,ast.FunctionDef)}
    new={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(ns['_compiled']).body if isinstance(n,ast.FunctionDef)}
    require(set(old)==set(new) and all(old[k]==new[k] for k in old if k!='execute'),'All admission, UUID, observer, joins, retirement, failure bodies bytecode-equivalent AST')
    source=ast.get_source_segment((H/(P+'latency-worker-v1.py')).read_text(),next(n for n in ast.parse((H/(P+'latency-worker-v1.py')).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='measure_latency'))
    require('.item(' not in source and '.cpu(' not in source and '.numpy(' not in source and 'end.synchronize()' in source,'No operand host transfer or extra scalar sync in timing body')
    calls=timing(ns);summary=ranks(ns)
    previous=sys.argv;sys.argv=[str(H/(P+'latency-worker-v1.py'))];out=io.StringIO()
    try:
        with contextlib.redirect_stdout(out):runpy.run_path(sys.argv[0],run_name='__main__')
    finally:sys.argv=previous
    require(out.getvalue().strip()=='DEFAULT_OFF_TP2_LATENCY_ROOT_AUTHORITY_REQUIRED','Physical default-off entry')
    assembly_path=H/(P+'latency-assemble-v1.py');assembly=runpy.run_path(str(assembly_path),run_name='source_assembly')
    require(assembly['_inverse']==assembly['_original'] and len(assembly['_seams'])==7,'Exact reviewed root assembler identity/decision inverse')
    previous=sys.argv;sys.argv=[str(assembly_path)];out=io.StringIO()
    try:
        with contextlib.redirect_stdout(out):runpy.run_path(sys.argv[0],run_name='__main__')
    finally:sys.argv=previous
    require(json.loads(out.getvalue())==dict(default_off=True,actions=0),'Physical root assembler default-off')
    return dict(schema='TP2_native_matched_latency_source_proof_v1',passed=True,source_review_passed=True,blockers=[],gates=8,negative_controls=summary['negatives']+1,worker=ref(H/(P+'latency-worker-v1.py')),prior_worker=ref(ns['_prior']),inverse_seams=len(ns['_seams']),assembler=ref(assembly_path),prior_assembler=ref(assembly['_prior']),assembler_inverse_seams=len(assembly['_seams']),timing=calls,rank_summary=summary,retained_actual_readout=ref(H/(P+'result-v1.json')),framework_imports=0,GPU_calls=0,actual_metadata_or_tensor_reads=0,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    result=check();path=H/(P+'latency-proof-v1.json')
    with path.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(passed=result['passed'],gates=result['gates'],negative_controls=result['negative_controls'],wall_seconds=result['wall_seconds'],proof=ref(path))))
