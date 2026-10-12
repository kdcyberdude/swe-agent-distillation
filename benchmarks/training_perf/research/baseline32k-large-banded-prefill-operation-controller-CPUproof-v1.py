"""CPU exact command/source and TEMPORARY own-FD ingress proof; no Docker calls."""
import ast
import copy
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
NEW=H/'baseline32k-large-banded-prefill-operation-controller-v1.py'
OLD=H/'baseline32k-D512-GQA-decode-controller-exec-tmpfs-v2.py'
PREP=H/'baseline32k-large-banded-prefill-operation-controller-PREP-v1.json'
OUT=H/'baseline32k-large-banded-prefill-operation-controller-CPUproof-v1.json'
checks=[]
def check(name,value):
    assert value,name;checks.append(name)
def reject(name,callback):
    try:callback()
    except (AssertionError,KeyError):check(name,True)
    else:raise AssertionError(name)
s=NEW.read_text();prior=OLD.read_text();pairs=json.loads(PREP.read_text())['source_pairs'];inverse=s
for before,after in reversed(pairs):
    assert inverse.count(after)==1;inverse=inverse.replace(after,before,1)
check('entire_parent_inverse_eight_declared_deltas',inverse==prior and len(pairs)==8)
spec=importlib.util.spec_from_file_location('controlled_short_op',NEW);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
tree=ast.parse(s);run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
command=next(n for n in ast.walk(run) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='command' for t in n.targets))
values=dict(owner='CPU_FIXTURE_ONLY',uuid='GPU-FIXTURE',runtime=types.SimpleNamespace(SNAPSHOT=Path('/snapshot_READONLY')),durable=Path('/NEW/output'),WORKER=m.WORKER,CANDIDATE=m.CANDIDATE,IMAGE=m.IMAGE,admission={'expected_sm':'8.9'},os=types.SimpleNamespace(sched_getaffinity=lambda _: {4,5},getgid=lambda:1000))
argv=eval(compile(ast.Expression(command.value),'<actual command AST>','eval'),values)
check('private_exec_tmpfs_bound',argv[argv.index('--tmpfs')+1]=='/tmp:size=134217728,exec,nosuid,nodev')
check('readonly_snapshot_and_candidate_mounts',any('target=/env,readonly' in x for x in argv) and any('target=/input/streamed.py,readonly' in x for x in argv))
check('native_worker_argv_matches_cli',argv[argv.index('/input/probe.py')+1:]==['--run','--output','/output/probe','--expected-uuid','GPU-FIXTURE','--expected-sm','8.9'])
check('120consumer_160soft_180queue', '120s' in argv and 'time.monotonic()-began < 160' in s and "queued['timeout_seconds'] == 180" in s)
check('host8GiB_networknone_readonly_dropcaps',argv[argv.index('--memory')+1]=='8g' and argv[argv.index('--network')+1]=='none' and '--read-only' in argv and argv[argv.index('--cap-drop')+1]=='ALL')
check('two_CPU_private_caches_and_32MiBretained',argv[argv.index('--cpus')+1]=='2' and 'TRITON_CACHE_DIR=/tmp/triton' in argv and 'runtime.footprint(durable) <= 32*2**20' in s)
check('readonly_runtime_before_create_and_start',s.count('runtime.verify_copy_runtime(admission)')==2)
check('numeric_checker_and_source_joins', 'checker.qualify_result(result)' in s and "result['source_sha256'] == sha(WORKER)" in s and "result['candidate_source_sha256'] == sha(CANDIDATE)" in s)
# Exercise actual gate with real own open-file-description locks, all in tempfile.
with tempfile.TemporaryDirectory() as td:
    root=Path(td);lab=root/'grpo_workstation_lab/orchestration';(lab/'gpu-leases').mkdir(parents=True)
    uuid='GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c';globalpath=lab/'lease.lock';gpupath=lab/'gpu-leases'/(uuid+'.lock')
    globalpath.touch();gpupath.touch();job=root/'queue/CPU_FIXTURE_ONLY';job.mkdir(parents=True)
    fixture=job/'fixture.json';fixture.write_text('{}');output=job/'worker';boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    authority={'queue_label':job.name,'GPU_index':4,'GPU_UUID':uuid,'boot_id':boot,'source_sha256':{str(NEW):m.sha(NEW)}}
    queued={'kind':'diagnostic','gpus':[4],'timeout_seconds':180,'cpu_threads':2,'max_ram_gib':8,'max_gpu_memory_mib':{'4':6144},'source_sha256':{str(NEW):m.sha(NEW),str(fixture):m.sha(fixture)}}
    def write(q,extra=None):
        raw=json.dumps(q).encode();(job/'job.json').write_bytes(raw)
        launch=dict(pid=os.getpid(),job_sha256=hashlib.sha256(raw).hexdigest(),source_sha256=q['source_sha256'],uuids=[uuid],boot_id=boot,cores=[4,5]);launch.update(extra or {})
        (job/'launch.json').write_text(json.dumps(launch))
    oldROOT,oldOS=m.ROOT,m.os;m.ROOT=root;m.os=types.SimpleNamespace(getpid=os.getpid,sched_getaffinity=lambda _: {4,5},readlink=os.readlink,environ={'CUDA_VISIBLE_DEVICES':uuid})
    gf=open(globalpath,'r+');vf=open(gpupath,'r+');fcntl.flock(gf,fcntl.LOCK_SH);fcntl.flock(vf,fcntl.LOCK_EX)
    try:
        write(queued);actual=m.queue_and_lease_gate(output,authority,fixture)
        check('actual_temp_own_globalSH_GPU_EX_FDgate',len(actual['owned_lease_FDs'])==2 and actual['CPU_ids']==[4,5])
        for key,value in [('kind','performance'),('gpus',[3]),('timeout_seconds',179),('cpu_threads',1),('max_ram_gib',7),('max_gpu_memory_mib',{'4':6143})]:
            bad=copy.deepcopy(queued);bad[key]=value;write(bad);reject('reject_'+key,lambda:m.queue_and_lease_gate(output,authority,fixture))
        write(queued,{'uuids':['GPU-WRONG']});reject('reject_wrong_UUID',lambda:m.queue_and_lease_gate(output,authority,fixture))
        write(queued,{'pid':os.getpid()+1});reject('reject_wrong_launch_PID',lambda:m.queue_and_lease_gate(output,authority,fixture))
        write(queued,{'cores':[4]});reject('reject_wrong_CPU_affinity',lambda:m.queue_and_lease_gate(output,authority,fixture))
        write(queued);fcntl.flock(vf,fcntl.LOCK_UN);reject('reject_unheld_own_GPU_FD',lambda:m.queue_and_lease_gate(output,authority,fixture));fcntl.flock(vf,fcntl.LOCK_EX)
        fcntl.flock(gf,fcntl.LOCK_UN)
        code="import fcntl,sys;f=open(sys.argv[1],'r+');fcntl.flock(f,fcntl.LOCK_SH);print('ready',flush=True);sys.stdin.read(1)"
        child=subprocess.Popen([sys.executable,'-B','-c',code,str(globalpath)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        try:
            assert child.stdout.readline().strip()=='ready'
            reject('unheld_own_globalFD_rejected_despite_other_SH_owner',lambda:m.queue_and_lease_gate(output,authority,fixture))
        finally:
            child.stdin.write('x');child.stdin.flush();child.wait(timeout=3)
    finally:
        gf.close();vf.close();m.ROOT,m.os=oldROOT,oldOS
for args,expected in [([],0),(['--run'],1),(['--unknown'],2)]:
    r=subprocess.run([sys.executable,'-B',str(NEW),*args],capture_output=True,text=True,timeout=5)
    check('defaultoff_or_incomplete_CLI_'+str(args),r.returncode==expected)
record=dict(schema='baseline32k_large_banded_prefill_operation_controller_CPUproof_v1',passed=True,checks=checks,source_pairs=pairs,
    controller_sha256=hashlib.sha256(NEW.read_bytes()).hexdigest(),predecessor_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),CPUproof_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    no_Docker_GPU_queue_calls=True,leases_scope='Onlytempfile own FLOCKREAD/WRITE and independentSHnegative, no actual lab files touched',qualification='CPU source/command/OFD/result checker only; actual GPU/nativecore numerical/cleanup outcomes held')
OUT.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),controller_sha256=record['controller_sha256'])))
