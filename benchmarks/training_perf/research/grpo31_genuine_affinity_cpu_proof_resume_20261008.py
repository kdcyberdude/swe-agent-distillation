"""Exec-affinity/inverse-source proof; no services, Docker, GPU or model loads."""
import ast
import copy
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import FunctionType,SimpleNamespace

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    import grpo31_genuine_supervisor_v3_resume_20261008 as current
    import grpo31_genuine_supervisor_v2_resume_20261008 as prior
    import grpo31_genuine_episode_entry_v2_resume_20261008 as entry
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(dict(name=name,passed=True))
    tree=copy.deepcopy(current._tree);counts=dict(preparation=0,admitted_plan=0,entry=0,launch=0,witness=0,gate=0)
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and node.value=='grpo31-genuine-episode-resume-20261008-preparation-v3.json':
            node.value='grpo31-genuine-episode-resume-20261008-preparation-v2.json';counts['preparation']+=1
        if isinstance(node,ast.Constant) and node.value=='grpo31-genuine-episode-resume-20261008-admitted-plan-v4.json':
            node.value='grpo31-genuine-episode-resume-20261008-admitted-plan-v3.json';counts['admitted_plan']+=1
        if isinstance(node,ast.Import):
            for alias in node.names:
                if alias.name=='grpo31_genuine_episode_entry_v2_resume_20261008':alias.name='grpo31_genuine_episode_entry_resume_20261008';counts['entry']+=1
        if isinstance(node,ast.FunctionDef) and node.name=='launch_command':
            check('launch_exact_exec_taskset_position',ast.unparse(ast.Module(body=node.body[-3:-1],type_ignores=[]))==
                "index = argv.index(manifest['command'][0])\nargv[index:index] = ['/usr/bin/taskset', '--cpu-list', ','.join(map(str, cpus))]")
            del node.body[-3:-1];counts['launch']+=1
        if isinstance(node,ast.FunctionDef) and node.name=='runtime_binding':
            for child in ast.walk(node):
                if isinstance(child,ast.Call) and ast.unparse(child.func)=='workers.append':
                    old=len(child.args[0].keywords);child.args[0].keywords=[k for k in child.args[0].keywords if k.arg!='CPU_affinity']
                    counts['witness']+=old-len(child.args[0].keywords)
                if isinstance(child,ast.Call) and ast.unparse(child.func)=='d.require' and len(child.args)==2 and isinstance(child.args[1],ast.Constant) \
                    and child.args[1].value=='Actual resident worker cgroup/epoch required':
                    check('actual_worker_affinity_not_declared_only',ast.unparse(child.args[0].values[-1])==
                        "sorted(os.sched_getaffinity(row['pid'])) == d.read(out / 'parent_launch_attempt.json')['service_CPUs']")
                    child.args[0]=child.args[0].values[0];counts['gate']+=1
    check('six_exact_affinity_path_seams',all(v==1 for v in counts.values()))
    check('inverse_full_supervisor_AST_identical',ast.dump(tree,include_attributes=False)==ast.dump(prior._tree,include_attributes=False))
    et=copy.deepcopy(entry._tree);count=0
    for node in ast.walk(et):
        if isinstance(node,ast.FunctionDef) and node.name=='main':
            for index,statement in enumerate(node.body):
                if isinstance(statement,ast.Expr) and ast.unparse(statement).startswith("authority.write(args.manifest.parent / 'actual-pre-episode-controls.json'"):
                    del node.body[index];count+=1;break
    check('one_preguard_scalar_witness_only',count==1 and ast.dump(et,include_attributes=False)==ast.dump(ast.parse(entry.PRIOR.read_text()),include_attributes=False))
    fake_manifest=dict(command=['/usr/bin/env','CUDA_VISIBLE_DEVICES=','/original/model/python','--same-source'])
    base_command=['systemd-run','--user','--property=RuntimeMaxSec=3300','--property=MemoryMax=68719476736',*fake_manifest['command']]
    fake_lease=SimpleNamespace(systemd_command=lambda manifest:list(base_command))
    ns=dict(current.__dict__,support=lambda:(None,fake_lease))
    bound=FunctionType(current.launch_command.__code__,ns)
    command=bound(fake_manifest,[46,47]);index=command.index('/usr/bin/taskset')
    check('model_command_and_environment_tail_unchanged',command[index+3:]==fake_manifest['command'])
    check('all_service_episode_routes_share_taskset',command[index:index+3]==['/usr/bin/taskset','--cpu-list','46,47']
        and command.count('/usr/bin/taskset')==1 and '--property=AllowedCPUs=46,47' in command)
    program="import json,os; print(json.dumps({'affinity':sorted(os.sched_getaffinity(0)),'CUDA':os.environ.get('CUDA_VISIBLE_DEVICES'),'threads':os.environ.get('OMP_NUM_THREADS')}))"
    actual=subprocess.run(['/usr/bin/taskset','--cpu-list','46,47','/usr/bin/env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=2','/usr/bin/python3','-c',program],
        capture_output=True,text=True,timeout=5,check=True)
    check('real_exec_child_CPU_env_exact',json.loads(actual.stdout)==dict(affinity=[46,47],CUDA='',threads='2'))
    check('no_framework_imports',not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton')))
    report=dict(schema='grpo31_genuine_exec_affinity_CPU_proof_v1',status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),
        check_count=len(checks),checks=checks,source_seams=counts,worker=dict(path=str(Path(current.__file__)),sha256=sha(current.__file__)),
        episode_entry=dict(path=str(Path(entry.__file__)),sha256=sha(entry.__file__)),proof_source=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),
        reused_source_lifetime_proof=dict(path=str(HERE/'grpo31-genuine-episode-resume-20261008-cpu-proof-v3.json'),sha256=sha(HERE/'grpo31-genuine-episode-resume-20261008-cpu-proof-v3.json')),
        CPU_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_calls=0,framework_imports=0,service_launches=0,Docker_calls=0,actual_episode_payload_reads=0,
        scope='Real CPU-only taskset child plus source inverse proves explicit exec-affinity route. No live model child or new service outcome is fabricated; actual resident sched_getaffinity and preguard episode witness remain mandatory next run.')
    path=HERE/'grpo31-genuine-episode-resume-20261008-affinity-cpu-proof-v1.json'
    with path.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),wall_seconds=report['wall_seconds'],peak_RSS_bytes=report['peak_RSS_bytes'])))


if __name__=='__main__':main()
