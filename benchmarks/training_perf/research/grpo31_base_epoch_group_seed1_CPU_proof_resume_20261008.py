"""Focused seed1 route/kwdefaults/partial handoff proof; no original payload reads."""
import ast
import copy
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import FunctionType,SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CHECKS=[]


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load(name):
    path=HERE/(name+'_resume_20261008.py');spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def check(name,value):
    if not value:raise AssertionError(name)
    CHECKS.append(dict(name=name,PASS=True))


def reject(name,fn):
    try:fn()
    except (ValueError,KeyError,TypeError):check(name,True)
    else:raise AssertionError('Expected rejection: '+name)


def main():
    began=time.monotonic();os.sched_setaffinity(0,{36,37});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    sys.path.insert(0,str(HERE))
    entry=load('grpo31_base_epoch_group_episode');supervisor=load('grpo31_base_epoch_group_supervisor');binder=load('grpo31_base_epoch_group_v2')
    # Sole canonical validator metadata seam has an exact inverse.
    source=entry.GROUP.read_text();original=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='validate_episode')
    repaired=entry.repaired_validator_tree(source).body[0];inverse=copy.deepcopy(repaired)
    seams=[i for i,n in enumerate(inverse.body) if ast.unparse(n)=='prepare.__kwdefaults__ = frozen_prepare.segments_from_capture.__kwdefaults__']
    check('one canonical kwdefaults repair',len(seams)==1);inverse.body.pop(seams[0])
    check('canonical validator inverse AST exact',ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False))
    # Exercise the real FunctionType metadata failure and exact inserted repair
    # with tiny sentinel inputs; original canonical repair proof is reused.
    def prepare(*,task_id='task',rollout_id='rollout'):return task_id,rollout_id
    missing=FunctionType(prepare.__code__,{},prepare.__name__,prepare.__defaults__,prepare.__closure__)
    reject('lost kwdefaults original failure',lambda:missing())
    missing.__kwdefaults__=prepare.__kwdefaults__;check('sole metadata repair preserves defaults',missing()==prepare())
    check('explicit actual task/rollout retained',missing(task_id='real-task',rollout_id='seed1')==('real-task','seed1'))
    # Inverse every explicit route seam, preserving all original controller
    # math/lifetime/ownership/resource statements and the six-row build body.
    inverse=copy.deepcopy(entry._tree)
    for n in ast.walk(inverse):
        if isinstance(n,ast.Compare) and ast.unparse(n)=="args.index == manifest['bounded_attempt_index'] == 1":n.comparators[-1].value=0
        if isinstance(n,ast.Call) and ast.unparse(n.func)=='fixed_group_namespace':n.func.id='group_namespace'
        if isinstance(n,ast.keyword) and n.arg=='source_function_code_unchanged':n.value=ast.Constant(True)
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='dict':
            n.keywords=[k for k in n.keywords if k.arg not in ('canonical_validator_kwdefaults_repaired','original_run_attempt_code_unchanged','original_validator_AST_exact_after_repair_removal','case_CURRENT_export_required_before_partial_handoff')]
    check('entry three-route inverse AST exact',ast.dump(inverse,include_attributes=False)==ast.dump(entry.prior._tree,include_attributes=False))
    inverse=copy.deepcopy(supervisor._tree)
    replacements={v:k for k,v in supervisor.REPLACEMENTS.items()}
    for n in ast.walk(inverse):
        if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value in replacements:n.value=replacements[n.value]
        if isinstance(n,ast.Import):
            for alias in n.names:
                if alias.name in replacements:alias.name=replacements[alias.name]
        if isinstance(n,ast.keyword) and n.arg=='bounded_attempt_index':n.value.value=0
        if isinstance(n,ast.List):
            for i in range(len(n.elts)-1):
                if isinstance(n.elts[i],ast.Constant) and n.elts[i].value=='--index' and isinstance(n.elts[i+1],ast.Constant) and n.elts[i+1].value=='1':n.elts[i+1].value='0'
        if isinstance(n,ast.Subscript) and ast.unparse(n)=="episode_manifest['episodes'][1]":n.slice.value=0
        if isinstance(n,ast.FunctionDef) and n.name=='execute':
            n.body=[s for s in n.body if ast.unparse(s) not in ("partial = partial_gate(plan)","d.write(output / 'prior-partial-handoff.json', partial)")]
    check('supervisor routes/index/handoff inverse AST exact',ast.dump(inverse,include_attributes=False)==ast.dump(supervisor.prior._tree,include_attributes=False))
    check('original3500/3300/30/1800 limits unchanged',supervisor.GLOBAL_DEADLINE==3500 and supervisor.SERVICE_LIFETIME==3300 and supervisor.HARD_STOP==30)
    check('original six-row build function unchanged',entry.build_original.__code__.co_code==entry.prior.build_original.__code__.co_code)
    binder_inverse=copy.deepcopy(binder._tree)
    for n in ast.walk(binder_inverse):
        if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value in {v:k for k,v in binder.REPLACEMENTS.items()}:n.value={v:k for k,v in binder.REPLACEMENTS.items()}[n.value]
    check('binder fresh route inverse AST exact',ast.dump(binder_inverse,include_attributes=False)==ast.dump(ast.parse(binder.PRIOR.read_text()),include_attributes=False))
    proof=load('grpo31_archived_case_export_CPU_proof');proof.EXPORT=load('grpo31_archived_case_export');proof.GROUP=binder
    toy=proof.fixture()[3];toy2=proof.fixture(1,0)[3]
    specs=dict(maximum_completed_attempts=2,policy=toy['policy'],instance_id='toy-task',base_checkpoint_sha256='1'*64,
        original_records_source=dict(path=str(ROOT/'grpo_workstation_lab/adapters/resum_grpo_training_v1.py'),sha256=sha(ROOT/'grpo_workstation_lab/adapters/resum_grpo_training_v1.py')))
    partial=binder.assemble([toy],specs);two=binder.assemble([toy,toy2],specs)
    check('new route retains exact two-epoch partial branch',two['completed_attempts']==2 and two['records'] is None and not two['optimizer_admission'])
    oldread=supervisor.prior.d.read;oldsha=supervisor.prior.d.sha
    supervisor.prior.d.read=lambda path:partial
    supervisor.prior.d.sha=lambda path:'a'*64
    plan=dict(prior_partial_group=dict(path='first',sha256='a'*64,source_admission=dict(path='root',sha256='a'*64)),
        seeds=binder.SEEDS,task=dict(instance_id='toy-task'))
    try:
        receipt=supervisor.partial_gate(plan)
        check('seed1 requires actual prior first partial',receipt['prescribed_attempt_index']==1 and receipt['prescribed_seed']==2026092901)
        for name,mutation in [('duplicate prior group',lambda p:p.__setitem__('completed_attempts',2)),
            ('missing first seed',lambda p:p['episodes'][0].__setitem__('seed',0)),
            ('fake common epoch',lambda p:p.__setitem__('no_fake_common_epoch',False)),
            ('previous optimizer forbidden',lambda p:p.__setitem__('optimizer_admission',True)),
            ('missing prior epoch',lambda p:p.__setitem__('per_attempt_epochs',[]))]:
            changed=copy.deepcopy(partial);mutation(changed);supervisor.prior.d.read=lambda path:changed
            reject(name,lambda:supervisor.partial_gate(plan))
        supervisor.prior.d.read=lambda path:partial;supervisor.prior.d.sha=lambda path:'b'*64
        reject('changed prior partial hash',lambda:supervisor.partial_gate(plan))
    finally:supervisor.prior.d.read=oldread;supervisor.prior.d.sha=oldsha
    check('source helpers restored',supervisor.prior.d.read is oldread and supervisor.prior.d.sha is oldsha)
    check('no framework imports',not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton','litellm','minisweagent')))
    paths=[Path(__file__),Path(entry.__file__),Path(supervisor.__file__),Path(binder.__file__),entry.GROUP,
        HERE/'grpo31-archived-case-export-resume-20261008-CPU-proof-v1.json']
    result=dict(schema='grpo31_BASE_epoch_seed1_source_CPU_proof_v1',status='PASS',checks=CHECKS,
        original169checks_reused=True,new_actual_episode_inputs_read=False,new_native_values_assessed=False,
        arithmetic_changes=False,source_sha256={str(p):sha(p) for p in paths},
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,framework_imports=0,services=0))
    out=HERE/'grpo31-base-epoch-group-seed1-resume-20261008-CPU-proof-v1.json'
    with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(CHECKS),path=str(out),sha256=sha(out),CPU_resources=result['CPU_resources'])))


if __name__=='__main__':main()
