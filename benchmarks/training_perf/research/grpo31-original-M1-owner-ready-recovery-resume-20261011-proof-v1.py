"""Bounded original owner-schema regression; no live process/network actions."""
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
P='grpo31-original-M1-owner-ready-recovery-resume-20261011-';R='grpo31-original-M1-compiler-ready-recovery-resume-20261011-'
OLD='grpo31-original-M1-runtime-next-resume-20261011-';OUT=H/(P+'proof-v1.json');PINS={};NEG=0;READ=0

def read(path):
    global READ
    path=Path(path);before=path.stat();assert 0<before.st_size<=2**21
    raw=path.read_bytes();after=path.stat()
    assert len(raw)==before.st_size and (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
    READ+=len(raw);assert READ<=32*2**20
    PINS[str(path)]=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());return raw

def load(path):
    module=ModuleType('_M1_actual_owner_source_proof');module.__file__=str(path)
    exec(compile(read(path),str(path),'exec'),vars(module));return module

def reject(call,kind=ValueError):
    global NEG
    try:call()
    except kind:NEG+=1;return
    raise AssertionError('Negative accepted')

def main():
    assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2);signal.alarm(120);began=time.monotonic();audited=[0]
    def audit(event,args):
        if event=='import':assert args[0].split('.')[0] not in ('torch','vllm','triton','transformers')
        if event=='open' and isinstance(args[0],(str,bytes)):
            path=Path(os.fsdecode(args[0])).absolute()
            if path.is_relative_to(ROOT):
                mode,flags=args[1],args[2];writing=flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC) or mode and any(k in mode for k in 'wa+')
                if writing:assert path==OUT
                else:
                    assert path.suffix in ('.py','.json','.md') and not path.is_relative_to(ROOT/'models')
                    size=path.stat().st_size;assert size<=2**21;audited[0]+=size;assert audited[0]<=32*2**20
    sys.addaudithook(audit)
    runtime=load(H/(P+'runtime-v1.py'));old_runtime=load(H/(R+'runtime-v1.py'))
    parent=load(H/(P+'parent-v1.py'));own=parent.ownership()
    owner_path=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M1CAP11E/startup-parent-owned-v1.json'
    failure_path=owner_path.with_name('startup-parent-failure-v1.json')
    owner=json.loads(read(owner_path));failure=json.loads(read(failure_path))
    assert failure['error']=="KeyError('pid')" and failure['owner']==owner
    assert set(owner)=={'unit','invocation_id','main_pid','control_group','cmdline','main_start_ticks','allowed_cmdlines'}
    read(parent.OWNERSHIP);assert PINS[str(parent.OWNERSHIP)]['sha256']==parent.OWNERSHIP_SHA
    class Ops:
        pid=owner['main_pid'];ticks=owner['main_start_ticks'];invocation=owner['invocation_id'];cgroup=owner['control_group'];command=owner['cmdline'];state='active'
        def show(self,unit):assert unit==owner['unit'];return dict(ActiveState=self.state,MainPID=str(self.pid),InvocationID=self.invocation,ControlGroup=self.cgroup)
        def cmdline(self,pid):assert pid==self.pid;return self.command
        def start_ticks(self,pid):assert pid==self.pid;return self.ticks
    ops=Ops()
    def identity():return own.identity(ops,owner['unit'],owner['allowed_cmdlines'],invocation=owner['invocation_id'])
    actual_identity=identity();assert actual_identity=={k:owner[k] for k in ('unit','invocation_id','main_pid','control_group','cmdline','main_start_ticks')}
    argv=owner['allowed_cmdlines'][1];model=argv[argv.index('--served-model-name')+1];port=int(argv[argv.index('--port')+1])
    manifest=dict(actor_argv=argv,resource_request=dict(ports=[port]));response_bytes=json.dumps(dict(data=[dict(id=model)])).encode()
    class Clock:
        now=0.
        def monotonic(self):return self.now
        def sleep(self,n):assert 0<=n<=1;self.now+=n
    class Response:
        status=200
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,cap):assert cap==65537;return response_bytes
    clock=Clock();gets=[];posts=[]
    def get(request,timeout):
        assert request.get_method()=='GET' and request.data is None and 0<timeout<=1
        assert request.full_url=='http://127.0.0.1:'+str(port)+'/v1/models'
        gets.append(request.full_url)
        if len(gets)==1:
            ops.command=owner['allowed_cmdlines'][2]  # Real permitted exec transition.
            raise urllib.error.URLError('RAM startup not yet HTTP ready')
        return Response()
    saved=(runtime.time,runtime.urllib.request.urlopen,runtime._request_and_capture)
    try:
        runtime.time=clock;runtime.urllib.request.urlopen=get
        reject(lambda:old_runtime.wait_HTTP_ready(manifest,owner,identity,270),KeyError);assert not gets
        def post(*args):posts.append(args);return dict(original_request_helper=True)
        runtime._request_and_capture=post
        result=runtime.request_and_capture(None,None,owner,None,None,manifest,None,owner_gate=identity,ready_deadline=270)
        expected={k:owner[k] for k in ('unit','main_pid','main_start_ticks','invocation_id','control_group')}
        assert len(gets)==2 and len(posts)==1 and result['HTTP_readiness']['owner_identity']==expected
        assert result['HTTP_readiness']['GET_attempts']==2 and identity()['cmdline']!=owner['cmdline']
        runtime.urllib.request.urlopen=lambda *args,**kwargs:Response()
        for name,value in (('pid',owner['main_pid']+1),('ticks',owner['main_start_ticks']+1),('invocation','0'*32),('cgroup','/wrong'),('command',['/wrong/actor']),('state','inactive')):
            original=getattr(ops,name);setattr(ops,name,value)
            reject(lambda:runtime.wait_HTTP_ready(manifest,owner,identity,270),(ValueError,RuntimeError))
            setattr(ops,name,original)
        changed=copy.deepcopy(owner);changed['unit']='wrong-unit'
        reject(lambda:runtime.wait_HTTP_ready(manifest,changed,identity,270))
        clock.now=270
        reject(lambda:runtime.request_and_capture(None,None,owner,None,None,manifest,None,owner_gate=identity,ready_deadline=270),TimeoutError)
        assert len(posts)==1
        clock.now=0
        def bad_post(*args):posts.append(args);raise TimeoutError('RAM original POST timeout')
        runtime._request_and_capture=bad_post
        reject(lambda:runtime.request_and_capture(None,None,owner,None,None,manifest,None,owner_gate=identity,ready_deadline=270),TimeoutError)
        assert len(posts)==2
    finally:runtime.time,runtime.urllib.request.urlopen,runtime._request_and_capture=saved
    before="expected={key:owner[key] for key in ('pid','start_ticks','boot_id','invocation_id','cgroup')}"
    after="expected={key:owner[key] for key in ('unit','main_pid','main_start_ticks','invocation_id','control_group')}"
    assert runtime._owner_compiled_source.replace(after,before)==runtime._owner_original_source
    assert runtime._request_and_capture.__code__ is not None and runtime._request_and_capture.__code__.co_filename==str(H/(OLD+'runtime-v1.py'))
    old_assembly=read(H/(R+'assembly-v1.py'));new_assembly=read(H/(P+'assembly-v1.py'))
    assert new_assembly.decode().replace(P,R)==old_assembly.decode()
    old_sha=hashlib.sha256(old_assembly).hexdigest();new_sha=hashlib.sha256(new_assembly).hexdigest()
    assert read(H/(P+'parent-v1.py')).decode().replace(P,R)==read(H/(R+'parent-v1.py')).decode()
    for name in ('worker-v1.py','site-v1.py'):assert read(H/(P+name)).decode().replace(P,R).replace(new_sha,old_sha)==read(H/(R+name)).decode()
    inherited=load(H/(OLD+'proof-v1.py'));inherited.P=P;inherited.read=read;inherited.PINS=PINS
    inherited.physical_worker(runtime);command=inherited.prelaunch(runtime)
    prep=json.loads(read(H/(P+'preparation-v1.json')));parent_prep=json.loads(read(H/(P+'parent-preparation-v1.json')))
    for name,spec in prep['packet'].items():assert read(spec['path']) and PINS[spec['path']]==spec
    for path,digest in json.loads(read(H/(R+'parent-preparation-v1.json')))['source_sha256'].items():assert parent_prep['source_sha256'][path]==digest
    saved_argv=sys.argv
    try:
        for target in (load(H/(P+'assembly-v1.py')),parent):
            sys.argv=[target.__file__]
            with contextlib.redirect_stdout(io.StringIO()) as stream:target.main()
            assert 'DEFAULT_OFF' in stream.getvalue()
    finally:sys.argv=saved_argv
    result=dict(schema='grpo31_original_M1_actual_owner_schema_CPU_source_proof_v1',passed=True,source_review_passed=True,blockers=[],
        gates=['Actual retained E owner and failure dictionaries; old KeyError reproduced before GET',
            'Real selected original ownership.identity with descriptor Ops returns actual record schema',
            'Corrected unit/main_PID/start/invocation/control_group equality and original allowed-command exec transition',
            'Changed process/unit/command/state and deadline reject; original POST called once/no retry',
            'Whole runtime inverse: exact actual owner field tuple only; original request/native/capture/cleanup unchanged',
            'Assembly/parent/worker/site source identity-only inverses and unchanged registered compiler provider',
            'Actual physical worker and parent→lease→owned command guards reach pre-action sentinels',
            'Complete predecessor map retention/default-off; fresh root authority/native request/readout held'],
        negative_controls=NEG,inherited_negative_controls=inherited.NEG,approved_command=command,
        actual_owner_fields=sorted(owner),original_identity_fields=sorted(actual_identity),source_and_metadata_pins=PINS,
        fixture_scope='Retained actual owner/failure metadata; actual ownership.identity and new readiness predicates execute. Ops/systemd/HTTP/time/request I/O and all physical fixture primitives are RAM collaborators only.',
        resource=dict(CPU_affinity=[43],math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-began,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_read_bytes=audited[0],
            framework_GPU_payload_header_DSO_archive_lock_service_queue_lease_actions=0),
        dispatch_ready=False,qualification=dict(actual_request=False,actual_operands=False,calibration=False,fit=False,wholecycle=False,gain=False))
    OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,gates=len(result['gates']),negatives=NEG,resource=result['resource'])))

if __name__=='__main__':main()
