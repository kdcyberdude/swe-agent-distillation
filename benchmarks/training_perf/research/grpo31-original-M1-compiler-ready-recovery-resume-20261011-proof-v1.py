"""Focused stdlib composition proof; actual Dynamo/native graph remains root-held."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import ModuleType
import urllib.error

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-compiler-ready-recovery-resume-20261011-'
R='grpo31-original-M1-runtime-next-resume-20261011-'
OUT=H/(P+'proof-v1.json');PINS={};NEG=0;READ=0

def read(path):
    global READ
    path=Path(path);before=path.stat();assert 0<before.st_size<=2**21
    raw=path.read_bytes();after=path.stat()
    assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
    assert len(raw)==before.st_size
    READ+=len(raw);assert READ<=32*2**20
    PINS[str(path)]=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    return raw

def load(path):
    module=ModuleType('_M1_compiler_ready_source_proof');module.__file__=str(path)
    exec(compile(read(path),str(path),'exec'),vars(module));return module

def reject(call,kind=ValueError):
    global NEG
    try:call()
    except kind:NEG+=1;return
    raise AssertionError('Negative accepted')

def readiness(runtime):
    """Actual GET/owner/deadline wrapper; HTTP and time are bounded RAM collaborators."""
    owner=dict(pid=41,start_ticks=42,boot_id='boot',invocation_id='inv',cgroup='/owned')
    manifest=dict(actor_argv=['--served-model-name','original-model'],resource_request=dict(ports=[18261]))
    model_bytes=b'{"data":[{"id":"original-model"}]}'
    class Clock:
        now=0.
        def monotonic(self):return self.now
        def sleep(self,n):assert 0<=n<=1;self.now+=n
    class Response:
        status=200
        def __init__(self,raw):self.raw=raw
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,cap):assert cap==65537;return self.raw[:cap]
    saved=(runtime.time,runtime.urllib.request.urlopen,runtime._request_and_capture)
    calls=[];post_calls=[];clock=Clock()
    def ready_get(request,timeout):
        assert request.get_method()=='GET' and request.data is None
        assert request.full_url=='http://127.0.0.1:18261/v1/models' and 0<timeout<=1
        calls.append('GET')
        if len(calls)==1:raise urllib.error.URLError('RAM not ready')
        return Response(model_bytes)
    def post_once(*args):
        assert len(calls)==2 and args[2] is owner
        post_calls.append('unchanged-request-helper');return dict(unchanged_helper=True)
    try:
        runtime.time=clock;runtime.urllib.request.urlopen=ready_get;runtime._request_and_capture=post_once
        result=runtime.request_and_capture(None,None,owner,None,None,manifest,None,
            owner_gate=lambda:copy.deepcopy(owner),ready_deadline=270)
        assert len(post_calls)==1 and result['HTTP_readiness']['GET_attempts']==2
        assert result['HTTP_readiness']['metadata_bytes']==len(model_bytes) and result['unchanged_helper']
        assert result['HTTP_readiness']['POST_attempts']==0 and result['HTTP_readiness']['owner_identity']==owner
        calls.clear();post_calls.clear();clock.now=0
        bad=dict(owner,pid=99)
        reject(lambda:runtime.wait_HTTP_ready(manifest,owner,lambda:bad,270));assert not calls
        for raw in (b'{"data":[{"id":"wrong"}]}',b'{"data":[{"id":"original-model"},null]}',b'{"data":null}',b'null',b'x'*65537):
            runtime.urllib.request.urlopen=lambda *args,raw=raw,**kwargs:Response(raw)
            reject(lambda:runtime.wait_HTTP_ready(manifest,owner,lambda:owner,270))
        runtime.urllib.request.urlopen=lambda *args,**kwargs:Response(b'not-json')
        reject(lambda:runtime.wait_HTTP_ready(manifest,owner,lambda:owner,270),json.JSONDecodeError)
        clock.now=270
        reject(lambda:runtime.request_and_capture(None,None,owner,None,None,manifest,None,
            owner_gate=lambda:owner,ready_deadline=270),TimeoutError);assert not post_calls
        clock.now=0;runtime.urllib.request.urlopen=lambda *args,**kwargs:Response(model_bytes)
        def failed_post(*args):post_calls.append('POST');raise TimeoutError('RAM unchanged POST failed')
        runtime._request_and_capture=failed_post
        reject(lambda:runtime.request_and_capture(None,None,owner,None,None,manifest,None,
            owner_gate=lambda:owner,ready_deadline=270),TimeoutError);assert post_calls==['POST']
        owners=iter((owner,dict(owner,cgroup='/changed')))
        reject(lambda:runtime.wait_HTTP_ready(manifest,owner,lambda:next(owners),270))
    finally:runtime.time,runtime.urllib.request.urlopen,runtime._request_and_capture=saved

def inverses(runtime,core):
    before='    namespace = dict(original.__func__.__globals__, _m1_snapshot=snapshot)'
    after='    namespace = compiler_namespace(original.__func__,snapshot,state)'
    bind="    mlp.forward = MethodType(namespace['forward'], mlp)"
    guard=("    require(namespace['forward'].__globals__ is sys.modules[COMPILER_MODULE].__dict__\n"
           "            and namespace['forward'].__module__ == COMPILER_MODULE\n"
           "            and sys.modules[COMPILER_MODULE]._m1_snapshot is snapshot, 'Coherent retained compiler-visible private globals')\n"+bind)
    assert core._compiled_source.replace(guard,bind).replace(after,before)==core._original_source
    original=read(H/(R+'parent-v1.py')).decode();current=read(H/(P+'parent-v1.py')).decode()
    ready="request_and_capture(assembly,ops,owner,row,witness,manifest,out,owner_gate=lambda:own.identity(ops,manifest['unit'],owner['allowed_cmdlines'],invocation=owner['invocation_id']),ready_deadline=started+270)"
    plain='request_and_capture(assembly,ops,owner,row,witness,manifest,out)'
    assert current.count(ready)==1 and current.replace(ready,plain).replace(P,R)==original
    original=read(H/(R+'assembly-v1.py')).decode();current=read(H/(P+'assembly-v1.py')).decode()
    assert current.replace(P,R)==original
    old_sha=hashlib.sha256(original.encode()).hexdigest();new_sha=hashlib.sha256(current.encode()).hexdigest()
    for name in ('worker-v1.py','site-v1.py'):
        assert read(H/(P+name)).decode().replace(P,R).replace(new_sha,old_sha)==read(H/(R+name)).decode()
    assert runtime._request_and_capture.__code__.co_filename==str(runtime.PRIOR)
    assert '2048' in read(runtime.PRIOR).decode()
    for name in ('core-v1.py','runtime-v1.py','assembly-v1.py','parent-v1.py','worker-v1.py','site-v1.py','Dynamo-CPU-v1.py'):
        compile(read(H/(P+name)),str(H/(P+name)),'exec')

def main():
    assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2);signal.alarm(120);began=time.monotonic();audited=[0]
    def audit(event,args):
        if event=='import':assert args[0].split('.')[0] not in ('torch','vllm','triton','transformers')
        if event=='open' and isinstance(args[0],(str,bytes)):
            path=Path(os.fsdecode(args[0])).absolute()
            if path.is_relative_to(ROOT):
                mode,flags=args[1],args[2];writing=flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC) or mode and any(k in mode for k in 'wa+')
                if writing:assert path==OUT
                else:
                    assert path.suffix in ('.py','.json','.md','.pyi') and not path.is_relative_to(ROOT/'models')
                    size=path.stat().st_size;assert size<=2**21;audited[0]+=size;assert audited[0]<=32*2**20
    sys.addaudithook(audit)
    inherited=load(H/(R+'proof-v1.py'));inherited.P=P;inherited.read=read;inherited.PINS=PINS
    runtime=load(H/(P+'runtime-v1.py'));core=runtime.capture_core()
    parent=load(H/(P+'parent-v1.py'));assembly=load(H/(P+'assembly-v1.py'))
    assert parent._inverse==parent._startup_compiled
    inverses(runtime,core);readiness(runtime)
    inherited.physical_worker(runtime);command=inherited.prelaunch(runtime)
    replay=inherited.replay_controls(runtime)
    module=sys.modules[core.COMPILER_MODULE];forward=module.__dict__['forward']
    assert forward.__globals__ is vars(module) and forward.__module__==core.COMPILER_MODULE
    assert callable(module._m1_snapshot)
    reject(lambda:core.compiler_namespace(forward,lambda *args:None,{}))
    saved=sys.argv
    try:
        for target in (assembly,parent,load(H/(P+'Dynamo-CPU-v1.py'))):
            sys.argv=[target.__file__]
            with contextlib.redirect_stdout(io.StringIO()) as stream:target.main()
            assert 'DEFAULT_OFF' in stream.getvalue()
    finally:sys.argv=saved
    prior=json.loads(read(H/(R+'proof-v1.json')));assert prior['passed'] is True
    private=json.loads(read(H/(P+'preparation-v1.json')));parent_prep=json.loads(read(H/(P+'parent-preparation-v1.json')))
    for name,spec in private['packet'].items():assert read(spec['path']) and PINS[spec['path']]==spec
    for path,digest in json.loads(read(H/(R+'parent-preparation-v1.json')))['source_sha256'].items():
        assert parent_prep['source_sha256'][path]==digest
    assert parent_prep['private_assembly_preparation']==PINS[str(H/(P+'preparation-v1.json'))]
    result=dict(schema='grpo31_original_M1_private_compiler_readiness_CPU_source_proof_v1',passed=True,
        gates=['Whole native core inverse except coherent private compiler-module binding',
        'Whole parent inverse except new names and original owner-guard HTTP readiness call',
        'Assembly/worker/site whole predecessor inverses; physical identity and all inherited guards retained',
        'Actual physical worker→assembly→native exec sentinel with source-derived RAM authorities',
        'Actual physical queue→parent.run→lease.launch→owned command→pre-LAB-lock sentinel',
        'Actual selected native-style forward globals/module/sys.modules/snapshot identities agree',
        'Compiler module collision rejected; state owns module before compilation and retains on failure',
        'Known warmup skip and actual graph/copy/fan-in/once/failed-storage callbacks reused unchanged',
        'Real readiness wrapper owner/model/cap/deadline negatives; no POST before ready or failed-POST retry',
        'Original2048 body/native request helper retained byte-identically; no sampler/math change',
        'Complete predecessor source-map retention plus new source/CPU compiler-screen providers',
        'Default-off entries import no framework and issue no authority'],negative_controls=NEG,
        inherited_negative_controls=inherited.NEG,reused_capture_controls=replay,approved_command=command,
        source_and_metadata_pins=PINS,actual_Dynamo_CPU_test_passed=False,
        unchanged_runtime_callback_contract_reused=PINS[str(H/(R+'proof-v1.json'))],
        fixture_scope='Real selected factory/callback and physical entry guards; only primitives, model/owner observations, HTTP/time, locks and authorities are RAM descriptor collaborators. No actual native/fullgraph/request coverage claimed.',
        before_LAB_lock_reservation_systemd=True,root_authority_issued=False,dispatch_ready=False,
        resource=dict(CPU_affinity=[43],math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-began,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_read_bytes=audited[0],
            framework_GPU_service_queue_lease_actions=0,payload_header_DSO_archive_bytes=0),
        qualification=dict(native_FULLgraph=False,actual_request=False,actual_operands=False,calibration=False,fit=False,wholecycle=False,gain=False))
    OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,gates=len(result['gates']),negatives=NEG,resource=result['resource'])))

if __name__=='__main__':main()
