"""CPU-only exact parent inverse, command, own temporary OFD ingress and result-gate proof."""
import ast
import copy
from datetime import datetime,timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types

H=Path(__file__).parent
NEW=H/'baseline32k-D512-online-GQA-prefill-operation-controller-v1.py'
OLD=H/'baseline32k-large-banded-prefill-long-shape-GPU1-controller-v1.py'
PREP=H/'baseline32k-D512-online-GQA-prefill-operation-controller-PREP-v1.json'
WORKER=H/'baseline32k-D512-online-GQA-prefill-operation-worker-v1.py'
OUT=H/'baseline32k-D512-online-GQA-prefill-operation-controller-CPUproof-v1.json'
checks=[]
def check(name,value):
    assert value,name;checks.append(name)
def reject(name,fn):
    try:fn()
    except AssertionError:check(name,True)
    else:raise AssertionError(name)
def pin(path):
    raw=path.read_bytes();return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def load(path):
    spec=importlib.util.spec_from_file_location('CPU_'+path.stem.replace('-','_'),path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
s=NEW.read_text();pairs=json.loads(PREP.read_text())['source_pairs'];inverse=s
for before,after in reversed(pairs):check('unique_parent_delta_'+str(pairs.index([before,after])),inverse.count(after)==1);inverse=inverse.replace(after,before,1)
check('whole_parent_inverse_nine_exact_changes',inverse==OLD.read_text() and len(pairs)==9)
compile(s,str(NEW),'exec');m=load(NEW);worker=load(WORKER)
check('CPU_imports_no_framework','torch' not in sys.modules and 'triton' not in sys.modules)
tree=ast.parse(s);run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
assignment=next(n for n in ast.walk(run) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='command' for t in n.targets))
UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
values=dict(owner='CPU_ONLY',uuid=UUID,runtime=types.SimpleNamespace(SNAPSHOT=Path('/READ_ONLY')),durable=Path('/OWNED'),WORKER=m.WORKER,CANDIDATE=m.CANDIDATE,IMAGE=m.IMAGE,admission={'expected_sm':'12.0'},os=types.SimpleNamespace(sched_getaffinity=lambda _: {4,5},getgid=lambda:1000))
argv=eval(compile(ast.Expression(assignment.value),'<actual parent command>','eval'),values)
check('actual_frozen_worker_argv',argv[argv.index('/input/probe.py')+1:]==['--run','--output','/output/probe','--expected-uuid',UUID,'--expected-sm','12.0'])
check('actual_candidate_and_worker_mounts',any('target=/input/online-prefill.py,readonly' in x for x in argv) and any('target=/input/probe.py,readonly' in x for x in argv))
check('120consumer_160soft_180queue_8GiB2CPU','120s' in argv and 'time.monotonic()-began < 160' in s and "queued['timeout_seconds'] == 180" in s and argv[argv.index('--memory')+1]=='8g' and argv[argv.index('--cpus')+1]=='2')
check('readonly_runtime_before_create_and_start',s.count('runtime.verify_copy_runtime(admission)')==2)
check('private_exec_networknone_32MiB_retained',argv[argv.index('--tmpfs')+1]=='/tmp:size=134217728,exec,nosuid,nodev' and argv[argv.index('--network')+1]=='none' and 'runtime.footprint(durable) <= 32*2**20' in s)
check('exact_owned_container_cleanup_preserved',"actual['Id'] == cid and actual['Config']['Labels']['gemma-swe.unsloth-owner'] == owner" in s and "['docker', 'stop', '-t', '5', cid]" in s and "['docker', 'rm', cid]" in s)
# Actual ingress and inherited-lock parser, only private temp paths/own FDs.
with tempfile.TemporaryDirectory() as td:
    root=Path(td);lab=root/'grpo_workstation_lab/orchestration';(lab/'gpu-leases').mkdir(parents=True)
    globalpath=lab/'lease.lock';gpupath=lab/'gpu-leases'/(UUID+'.lock');globalpath.touch();gpupath.touch()
    job=root/'queue/CPU_FIXTURE';job.mkdir(parents=True);fixture=job/'AP.json';fixture.write_text('{}')
    authority=dict(queue_label=job.name,GPU_index=0,GPU_UUID=UUID,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),source_sha256={str(NEW):m.sha(NEW)})
    queued=dict(kind='diagnostic',gpus=[0],timeout_seconds=180,cpu_threads=2,max_ram_gib=8,max_gpu_memory_mib={'0':4096},source_sha256={str(NEW):m.sha(NEW),str(fixture):m.sha(fixture)})
    def write(q,extra=None):
        raw=json.dumps(q).encode();(job/'job.json').write_bytes(raw)
        launch=dict(pid=os.getpid(),job_sha256=hashlib.sha256(raw).hexdigest(),source_sha256=q['source_sha256'],uuids=[UUID],boot_id=authority['boot_id'],cores=[4,5]);launch.update(extra or {})
        (job/'launch.json').write_text(json.dumps(launch))
    priorROOT,priorOS=m.ROOT,m.os;m.ROOT=root;m.os=types.SimpleNamespace(getpid=os.getpid,sched_getaffinity=lambda _: {4,5},readlink=os.readlink,environ={'CUDA_VISIBLE_DEVICES':UUID})
    gf=globalpath.open('r+');vf=gpupath.open('r+');fcntl.flock(gf,fcntl.LOCK_SH);fcntl.flock(vf,fcntl.LOCK_EX)
    try:
        write(queued);got=m.queue_and_lease_gate(job/'worker',authority,fixture)
        check('actual_temp_own_globalSH_GPU0EX_FD_gate',len(got['owned_lease_FDs'])==2)
        for key,value in [('gpus',[1]),('max_gpu_memory_mib',{'0':4095}),('kind','performance'),('cpu_threads',1)]:
            bad=copy.deepcopy(queued);bad[key]=value;write(bad);reject('actual_ingress_reject_'+key,lambda:m.queue_and_lease_gate(job/'worker',authority,fixture))
        write(queued,{'uuids':['GPU-WRONG']});reject('actual_ingress_reject_UUID',lambda:m.queue_and_lease_gate(job/'worker',authority,fixture))
        write(queued);fcntl.flock(vf,fcntl.LOCK_UN);reject('actual_ingress_reject_unheld_own_GPU_FD',lambda:m.queue_and_lease_gate(job/'worker',authority,fixture))
    finally:
        gf.close();vf.close();m.ROOT=priorROOT;m.os=priorOS
identity=next(n for n in ast.walk(run) if isinstance(n,ast.Assert) and "admission['GPU_index']" in ast.unparse(n.test))
namespace={'admission':dict(GPU_index=0,GPU_UUID=UUID,expected_sm='12.0')}
def guard():exec(compile(ast.Module(body=[identity],type_ignores=[]),'<actual static identity>','exec'),namespace)
guard();check('actual_static_GPU0_SM120_identity',True)
for key,value in [('GPU_index',1),('GPU_UUID','GPU-WRONG'),('expected_sm','8.9')]:
    previous=namespace['admission'][key];namespace['admission'][key]=value;reject('static_identity_reject_'+key,guard);namespace['admission'][key]=previous
metric=dict(finite=True,relative_L2=.001,normalized_error_quantiles=[0.,.001,.002,.003,.004])
row=dict(passed=True,candidate_errors=metric,native_errors=metric,LSE_errors={'passed':True})
r=dict(closed=True,cases=[row]*len(worker.CASES),reference_sanity={'passed':True},repeat={'passed':True},maximum_Torch_allocated_bytes=worker.MAX_GPU_BYTES)
check('actual_pure_FW_LSE_checker_good_fixture',worker.qualify_result(r))
for name,patch in [('closed',dict(closed=False)),('error',dict(error='actual compiler failure')),('missing_case',dict(cases=[row])),('LSE',dict(cases=[dict(row,LSE_errors={'passed':False})]*len(worker.CASES))),('memory',dict(maximum_Torch_allocated_bytes=worker.MAX_GPU_BYTES+1))]:
    check('actual_numeric_checker_reject_'+name,not worker.qualify_result(dict(r,**patch)))
check('parent_checker_source_binding_keys',"result['retained_control_basis_source_sha256'] == checker.CONTROL_BASIS_SHA" in s and "result['source_sha256'] == sha(WORKER)" in s and 'checker.qualify_result(result)' in s)
result=subprocess.run([sys.executable,'-B',str(NEW)],text=True,capture_output=True,check=True);check('default_off_parent',json.loads(result.stdout)['default_off'] is True)
priorproof=H/'baseline32k-large-banded-prefill-operation-controller-CPUproof-v1.json'
check('reused_prior_complete_own_FD_negative_proof',pin(priorproof)['sha256']=='b02b28833de730816925579d885a843785af3fe056a762a4eb098f6f2bd0f38a')
r=dict(schema='baseline32k_D512_online_GQA_prefill_operation_controller_CPUproof_v1',passed=True,CPU_only=True,created_UTC=datetime.now(timezone.utc).isoformat(),check_count=len(checks),checks=checks,source_pairs=pairs,source_pins=[pin(p) for p in [NEW,OLD,WORKER,Path(__file__),priorproof]],reused_full_prior_OFD_proof=pin(priorproof),scope='CPU source inverse/default-off/actual command/temp own inheritedFD ingress/numeric qualifier only; actual GPU compile/semantics/cleanup held')
OUT.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),receipt=str(OUT))))
