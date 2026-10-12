"""Focused actual gate/constructor source proof; no native runtime operations."""
import ast,copy,hashlib,io,json,os,resource,sys,time
from pathlib import Path
from types import ModuleType,SimpleNamespace as NS
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='e2b-grpo-native-M2-graph-affinity-context-prep-resume-20261011-'
G='e2b-grpo-native-M2-graph-prep-resume-20261011-'
A='e2b-grpo-native-M2-graph-assembly-resume-20261011-'
GATES=[];NEG=[];PINS={};READ=0
def raw(path):
    global READ
    path=Path(path);b=path.read_bytes();READ+=len(b);assert READ<=64*2**20
    PINS[str(path)]=dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest());return b
def load(path):
    m=ModuleType('_affinity_source');m.__file__=str(path);exec(compile(raw(path),str(path),'exec'),vars(m));return m
def gate(name,ok):assert ok,name;GATES.append(name)
def reject(name,fn,message=None):
    try:fn()
    except (ValueError,AssertionError) as error:
        if message is not None:assert str(error)==message
        NEG.append(name);return
    raise AssertionError(name)

def main():
    started=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    physical=dict(bytes=0,opens=0,max_file_bytes=0)
    def audit(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0]));path=path if path.is_absolute() else Path.cwd()/path
        if not path.is_relative_to(ROOT):return
        mode=args[1]
        if mode is not None and any(f in mode for f in ('w','a','+','x')):
            assert path==H/(P+'proof-v1.json');return
        assert path.is_relative_to(H) and path.suffix in ('.py','.json','.md')
        size=path.stat().st_size;assert 0<size<=2**21
        physical['bytes']+=size;physical['opens']+=1;physical['max_file_bytes']=max(physical['max_file_bytes'],size)
        assert physical['bytes']<=64*2**20
    sys.addaudithook(audit)
    worker=load(H/(P+'worker-v1.py'));ns=worker.namespace()
    old=worker.original().namespace();before,_=old['fork_source']();after,seams=ns['fork_source']()
    gate('whole actual fork lifecycle inverse except pre-rejection export',after.replace(worker.AFTER,worker.BEFORE)==before and len(seams)==len(old['fork_source']()[1])+1)
    binding='_graph_head=_graph_check_head,_current_graphics_gate=owner.current_graphics_gate'
    gate('whole actual worker inverse except private callback global',ns['_context_worker_source'].replace('_affinity_failure_context=_affinity_failure_context,'+binding,binding)==ns['_original_worker_source'])
    gate('fresh physical worker identity and PREP binding',ns['__file__']==str(H/(P+'worker-v1.py')) and str(ns['PREPARATION'])==str(H/(P+'preparation-v1.json')))
    run=next(n for n in ast.parse(after).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    node=next(n for n in ast.walk(run) if isinstance(n,ast.FunctionDef) and n.name=='gate')
    writes=[];behavior={'failure':None}
    class Sink:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def write(self,b):writes.append(b);return len(b)
        def flush(self):pass
        def fileno(self):return 123
    def ram_open(path,flags,mode):
        assert str(path)=='/RAM/affinity-output/affinity-failure-context.json'
        assert flags==os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW and mode==0o600
        if behavior['failure']:raise behavior['failure']
        return 123
    ram_os=NS(open=ram_open,fdopen=lambda fd,mode:Sink(),fsync=lambda fd:None,
        O_CREAT=os.O_CREAT,O_EXCL=os.O_EXCL,O_WRONLY=os.O_WRONLY,O_NOFOLLOW=os.O_NOFOLLOW)
    saved_os=worker.os;saved_proc=worker.proc_identity
    worker.os=ram_os;worker.proc_identity=lambda pid,tid=None:dict(pid=pid,tid=tid,start_ticks=1000+(tid or pid))
    class ProcPath:
        def __init__(self,parts=()):self.parts=parts
        def __truediv__(self,x):return ProcPath(self.parts+(str(x),))
        def glob(self,pattern):assert pattern=='*';return [NS(name=str(int(self.parts[-2])*10+1))]
    def invoke(bad=None,failure=None,gone=False):
        writes.clear();behavior['failure']=failure
        record=dict(status='starting',arms=[],peak_resources=dict(aggregate_RSS_bytes=0,GPU0_added_MiB=0))
        def affinity(tid):
            if gone:raise ProcessLookupError()
            return {99} if tid==bad else ({2} if tid==101 else {0,1})
        scope=dict(require=worker.require,time=NS(monotonic=lambda:0),began=0,parent=10,baseline=dict(gpus=[dict(memory_mib=0)]),
            output='/RAM/affinity-output',plan=dict(graphics_session={}),record=record,parent_cores={2},actor_cores={0,1},
            check_owners=lambda *a,**k:(dict(gpus=[dict(memory_mib=0)]),{10:dict(rss=1),20:dict(rss=1)}),
            Path=lambda p:ProcPath((p,)),os=NS(sched_getaffinity=affinity),_affinity_failure_context=worker.failure_context)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'actual-generated-gate','exec'),scope)
        return scope['gate'],record
    try:
        fn,record=invoke();fn();gate('unchanged allowed masks create no export',not writes and 'affinity_failure_context' not in record)
        for tid,role,pid in [(101,'coordinator_thread',10),(201,'owned_actor_thread',20)]:
            fn,record=invoke(tid);reject('actual '+role+' rejection',fn,'Owned thread escaped actor-only CPU partition')
            row=json.loads(writes[0]);gate('bounded '+role+' PID/TID/start/mask/stage export',len(writes)==1 and len(writes[0])<=16384 and row['PID']==pid and row['TID']==tid and row['role']==role and row['process_identity']['start_ticks']==1000+pid and row['thread_identity']['start_ticks']==1000+tid and row['observed_mask']==[99] and row['predicate_passed'] is False and row['stage']['lifecycle_status']=='starting' and row['stage']['completed_arms']==0 and row['affinity_changed'] is False)
        fn,record=invoke(201,OSError('RAM-only denied export'));reject('secondary export failure preserves primary',fn,'Owned thread escaped actor-only CPU partition')
        gate('secondary failure bounded and no invented context',not writes and len(record['affinity_context_secondary_errors'])==1 and 'affinity_failure_context' not in record)
        fn,record=invoke(201,FileExistsError('retained first context'));reject('already retained context preserves primary',fn,'Owned thread escaped actor-only CPU partition');gate('create-only first context retained',not writes and 'affinity_context_secondary_errors' not in record)
        fn,record=invoke(gone=True);fn();gate('original departed-thread skip preserved',not writes)
    finally:worker.os=saved_os;worker.proc_identity=saved_proc
    assembly=load(H/(P+'assemble-v1.py'));prior=assembly.original();original_controller=prior.controller
    calls=[]
    prior.controller=lambda:NS(diagnostic_gate=lambda q,r,w:calls.append((q,r,w)))
    original_loader=assembly.original;assembly.original=lambda:prior
    try:
        constructor=assembly.namespace();body,changed,swaps=constructor['_worker_binding_source_inverse'];inverse=changed
        for a,b in reversed(swaps):inverse=inverse.replace(b,a)
        gate('whole worker-binding inverse has only path and label',inverse==body and len(swaps)==2)
        inherited=load(H/(A+'proof-v1.py'));inherited.raw=raw
        prep_path=H/(P+'preparation-v1.json');prep=json.loads(raw(prep_path));prep_ref=PINS[str(prep_path)]
        inherited.fixture.__globals__['H']=H
        actual,args=inherited.fixture(assembly,prep,prep_ref)
        for schedule in ('serial','concurrent'):
            changed_args=copy.deepcopy(args);changed_args[4]['request_schedule']=schedule
            actual['OUTPUTS'].clear();actual['OUTPUTS'].update(assembly.output_paths(schedule));result=actual['construct'](*changed_args)
            gate('actual '+schedule+' constructor fresh identities with unchanged cohort',result['manifest']['command'][1]==str(H/(P+'worker-v1.py')) and 'affinity_context_'+schedule in result['manifest']['label'] and result['plan']['graph_configuration']==prior.GRAPH_CONFIG and result['plan']['native_M2_operands']==prep['operands'] and result['plan']['budget']==prep['root_plan_skeleton']['budget'] and result['plan']['source_sha256']=={**prep['source_sha256'],prep_ref['path']:prep_ref['sha256']})
        gate('same inherited diagnostic invoked for both schedules',len(calls)==2)
        wrong=copy.deepcopy(result);wrong['manifest']['command'][1]=str(H/(G+'worker-v1.py'));reject('stale worker identity',lambda:actual['_worker_binding'](wrong))
        reject('unknown schedule',lambda:assembly.output_paths('unknown'))
    finally:prior.controller=original_controller;assembly.original=original_loader
    issuer=load(H/(P+'issue-v1.py'));code,old_code,swaps=issuer.source();inverse=code
    for a,b in reversed(swaps):inverse=inverse.replace(b,a)
    gate('whole issuer inverse only fresh identities and PREP pin',inverse==old_code and len(swaps)==5)
    for name in ('worker-v1.py','assemble-v1.py','issue-v1.py'):
        prior_argv=sys.argv;sys.argv=['default-off-source-proof']
        try:exec(compile(raw(H/(P+name)),str(H/(P+name)),'exec'),dict(__name__='__main__',__file__=str(H/(P+name)),print=lambda *a,**k:None))
        finally:sys.argv=prior_argv
    gate('all physical entries default off without framework/runtime actions','torch' not in sys.modules and 'vllm' not in sys.modules)
    out=dict(schema='e2b_graph2_affinity_context_source_proof_v1',passed=True,source_review_passed=True,blockers=[],gates=GATES,negatives=NEG,source_pins=PINS,
        collaborator_scope='Actual generated native gate and original pure constructor; proc identities, affinity leaves and export FD are strict RAM descriptors. Original unchanged diagnostic gate is a call/input sentinel. No actual failing thread, queue, model, native execution or authority is claimed.',
        qualifications=dict(actual_affinity_context=False,actual_root_admission=False,numerical=False,actor_gain=False,whole_cycle=False),
        resource=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',explicit_read_bytes=READ,all_project_reads=physical,wall_seconds=time.monotonic()-started,max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    p=H/(P+'proof-v1.json');assert not p.exists();p.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(dict(passed=True,gates=len(GATES),negatives=len(NEG),resource=out['resource'])))
if __name__=='__main__':main()
