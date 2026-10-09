"""Synthetic exact held-manifest/seed1-index repair proof; no actual density read."""
import ast
import copy
from datetime import datetime,timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_base_epoch_group_readout_v2_resume_20261008 as r
import grpo31_base_epoch_group_readout_resume_20261008 as old
CHECKS=[]


def check(name,value):
    if not value:raise AssertionError(name)
    CHECKS.append(dict(name=name,PASS=True))


def reject(name,fn):
    try:fn()
    except (ValueError,KeyError,TypeError):check(name,True)
    else:raise AssertionError('Expected rejection: '+name)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    began=time.monotonic();os.sched_setaffinity(0,{36,37});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    inverse=copy.deepcopy(r._tree);changed=0
    new="set(job) - set(prepared_manifest) == {'dispatch_allowed'} and job['dispatch_admitted'] is False and (job['default_off'] is True) and (prepared_manifest['dispatch_admitted'] is False) and (prepared_manifest['default_off'] is True) and (job['dispatch_allowed'] is True)"
    for node in ast.walk(inverse):
        if isinstance(node,ast.BoolOp) and ast.unparse(node)==new:
            replacement=ast.parse("set(job)-set(prepared_manifest)=={'dispatch_allowed'} and job['dispatch_admitted'] is True and job['default_off'] is False",mode='eval').body
            node.__dict__.clear();node.__dict__.update(replacement.__dict__);changed+=1
        if isinstance(node,ast.Constant) and node.value=='grpo31-base-epoch-group-seed1-resume-20261008-readout-preparation-v2.json':
            node.value='grpo31-base-epoch-group-seed1-resume-20261008-readout-preparation-v1.json'
    check('original reader body inverse exact except explicit CPU route',changed==1 and ast.dump(inverse,include_attributes=False)==ast.dump(old._tree,include_attributes=False))
    original_affinity=ast.parse(inspect.getsource(old.episode_affinity_gate));inverse_affinity=copy.deepcopy(r._affinity_tree)
    for node in ast.walk(inverse_affinity):
        if isinstance(node,ast.keyword) and node.arg in ('bounded_attempt_index','requested_attempt_index'):node.value.value=0
        if isinstance(node,ast.Compare) and ast.unparse(node)=="manifest['bounded_attempt_index'] != 1":node.comparators[0].value=0
    check('original affinity body inverse exact',ast.dump(original_affinity,include_attributes=False)==ast.dump(inverse_affinity,include_attributes=False))
    def density(tree):
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='assess')
        return next(n for n in fn.body if isinstance(n,ast.For) and ast.unparse(n.target)=='(index, (call, training, case))')
    check('all-action density loop AST exactly unchanged',ast.dump(density(r._tree),include_attributes=False)==ast.dump(density(old._tree),include_attributes=False))
    check('original numeric/service/passive helpers source-identical',r.numeric_episode_gate is old.numeric_episode_gate and r.service_affinity_gate is old.service_affinity_gate)
    episode_out=r.ROOT/'synthetic-episode';props={'CPU_affinity':[18,19]};owner={'invocation_id':'synthetic-owned-epoch'};manifest={'bounded_attempt_index':1}
    witness=dict(manifest_path=str(episode_out/'manifest.json'),artifact_root=str(episode_out),CPU_affinity=[18,19],CUDA_VISIBLE_DEVICES='',
        CPU_thread_environment=dict(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'),episode_timeout_seconds=1800,retry_count=0,
        bounded_attempt_index=1,requested_attempt_index=1,planned_attempts=6,invocation_id='synthetic-owned-epoch')
    r.episode_affinity_gate(witness,props,owner,manifest,episode_out);check('actual seed1 metadata accepted with original affinity controls',True)
    reject('old zero-route rejects correct seed1 witness',lambda:old.episode_affinity_gate(witness,props,owner,manifest,episode_out))
    for name,field,value in [('wrong bounded index','bounded_attempt_index',0),('wrong requested index','requested_attempt_index',0),
        ('foreign owner epoch','invocation_id','foreign'),('wrong affinity','CPU_affinity',[0,1]),('reduced original attempt limit','episode_timeout_seconds',120),
        ('changed retry semantics','retry_count',1),('changed group denominator','planned_attempts',2)]:
        reject(name,lambda field=field,value=value:r.episode_affinity_gate(dict(witness,**{field:value}),props,owner,manifest,episode_out))
    reject('wrong manifest attempt index',lambda:r.episode_affinity_gate(witness,props,owner,{'bounded_attempt_index':0},episode_out))
    baseline=r.read,r.sha;sha_map={};table={}
    source_path=str(r.ROOT/'synthetic-source.py');review_path=str(r.HERE/'synthetic-root-review.json');GPU_path=str(r.GPU_PLAN)
    src_sha='1'*64;review_sha='2'*64;plan_sha='3'*64;manifest_path=str(r.HERE/'synthetic-actual-manifest.json');manifest_sha='4'*64
    prepared_plan=dict(dispatch_admitted=False,default_off=True,source_sha256={source_path:src_sha},policy='unchanged')
    plan=dict(prepared_plan,dispatch_admitted=True,default_off=False,root_source_admission={'path':review_path,'sha256':review_sha},source_sha256={source_path:src_sha,review_path:review_sha})
    uuids=['GPU-synthetic-'+str(i) for i in (2,3,4,5)]
    job=dict(label=r.JOB.name,dispatch_admitted=False,default_off=True,gpus=[2,3,4,5],kind='diagnostic',diagnostic_timing=True,environment={},
        cpu_threads=21,max_ram_gib=144,timeout_seconds=3600,max_gpu_memory_mib={'2':23000,'3':23000,'4':23000,'5':30000},root_authorized_once=True,
        command=['/usr/bin/python3',str(r.HERE/'grpo31_base_epoch_group_supervisor_resume_20261008.py'),'--run','--plan',GPU_path,'--output','{output}'],
        source_sha256={**plan['source_sha256'],GPU_path:plan_sha})
    held=copy.deepcopy(job);held['source_sha256']={source_path:src_sha};job['dispatch_allowed']=True
    command=[s.replace('{output}',str(r.JOB/'worker')) for s in job['command']]
    launch=dict(command=command,gpus=job['gpus'],uuids=uuids,environment={'CUDA_VISIBLE_DEVICES':','.join(uuids)},job_sha256='5'*64,cores=list(range(21)),source_sha256=job['source_sha256'])
    receipt=dict(exit_code=0,reason='completed',timed_out=False,wall_seconds=391.,command=command,gpus=job['gpus'],label=r.JOB.name)
    spec=dict(GPU_manifest={'path':manifest_path,'sha256':manifest_sha},GPU_admitted_plan={'path':GPU_path,'sha256':plan_sha})
    table.update({str(r.JOB/'job.json'):job,str(r.JOB/'receipt.json'):receipt,str(r.JOB/'launch.json'):launch,manifest_path:job,
        str(r.MANIFEST_PREP):held,GPU_path:plan,str(r.GPU_PREP):prepared_plan,review_path:{'status':'synthetic-root-review'},
        str(r.ROOT/'grpo_workstation_lab/inventory/hardware.json'):{'gpus':[{'uuid':'GPU-synthetic-'+str(i)} for i in range(7)]}})
    sha_map.update({source_path:src_sha,review_path:review_sha,GPU_path:plan_sha,manifest_path:manifest_sha,str(r.JOB/'job.json'):'5'*64})
    sha_map.update({str(r.JOB/'sources'/v):v for v in job['source_sha256'].values()})
    try:
        r.read=lambda p:table[str(p)];r.sha=lambda p:sha_map[str(p)]
        check('complete synthetic held flags plus actual explicit plan admission',r.archive_gate(spec)[0] is plan)
        for name,field,value in [('changed queued dispatch flag','dispatch_admitted',True),('changed queued default flag','default_off',False),
            ('actual dispatch denied','dispatch_allowed',False),('resource cap changed','timeout_seconds',3601)]:
            previous=job[field];job[field]=value;reject(name,lambda:r.archive_gate(spec));job[field]=previous
        job['foreign_metadata']=True;reject('unapproved queued manifest extra',lambda:r.archive_gate(spec));del job['foreign_metadata']
        previous=plan['dispatch_admitted'];plan['dispatch_admitted']=False;reject('actual GPU plan unadmitted',lambda:r.archive_gate(spec));plan['dispatch_admitted']=previous
        previous=launch['uuids'];launch['uuids']=['foreign']*4;reject('foreign actual UUIDs',lambda:r.archive_gate(spec));launch['uuids']=previous
        previous=job['source_sha256'][source_path];job['source_sha256'][source_path]='9'*64;reject('changed source/archive digest',lambda:r.archive_gate(spec));job['source_sha256'][source_path]=previous
    finally:r.read,r.sha=baseline
    check('no frameworks or new actual arrays',not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton','litellm','minisweagent')))
    paths=[Path(__file__),Path(r.__file__),r.PRIOR_SEED1,Path(old.prior.episode_affinity_gate.__code__.co_filename)]
    value=dict(schema='grpo31_BASE_seed1_metadata_reader_repair_CPU_proof_v2',status='PASS',checks=CHECKS,
        original_density_loop_AST_exact=True,original_affinity_AST_exact_after_three_index_literal_inverse=True,
        source_sha256={str(p):digest(p) for p in paths},new_actual_arrays_or_density_or_training_metrics_assessed=False,
        old_failed_reader_result_promoted=False,scope='Exact held-manifest flags with actual admitted plan plus explicit seed1 preguard indices only. Original source/receipt/lease/capacity/numeric/all-current objective gates remain unchanged.',
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,framework_imports=0))
    output=HERE/'grpo31-base-epoch-group-seed1-resume-20261008-readout-CPU-proof-v2.json'
    with output.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(CHECKS),path=str(output),sha256=digest(output),CPU_resources=value['CPU_resources'])))


if __name__=='__main__':main()
