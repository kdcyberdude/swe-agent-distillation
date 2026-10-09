"""Small prospective admission tests; no actual episode/service data is read."""
import ast
import copy
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import FunctionType

HERE=Path(__file__).resolve().parent
READER=HERE/'grpo31_genuine_readout_resume_20261008.py'


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    spec=importlib.util.spec_from_file_location('prospective_genuine_reader',READER)
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r);checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(dict(name=name,passed=True))
    def reject(name,call):
        try:call()
        except (ValueError,KeyError):check(name,True)
        else:raise AssertionError(name)
    def write(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,allow_nan=False))
    sha=r.sha
    tree=ast.parse(READER.read_text())
    check('source_compiles',compile(tree,str(READER),'exec') is not None)
    check('readout_exact_worker_output_path',"output = JOB / 'worker'" in ast.unparse(tree))
    check('queue_reason_timed_out_schema',"receipt['reason'] == 'completed'" in ast.unparse(tree) and "receipt['timed_out'] is False" in ast.unparse(tree))
    run=subprocess.run(['/usr/bin/python3',str(READER)],capture_output=True,text=True,check=True,timeout=5)
    check('default_off_no_payload_framework_GPU',json.loads(run.stdout)==dict(status='DEFAULT_OFF',GPU_calls=0,framework_imports=0,payload_reads=0))
    with tempfile.TemporaryDirectory(prefix='grpo31-genuine-reader-proof-') as tmp:
        root=Path(tmp);here=root/'benchmarks/training_perf/research';here.mkdir(parents=True)
        jobpath=root/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v3';jobpath.mkdir(parents=True)
        gpu_prep=here/r.GPU_PREP.name;gpu_plan=here/r.GPU_PLAN.name;manifest_prep=here/r.MANIFEST_PREP.name
        worker=here/'grpo31_genuine_supervisor_v2_resume_20261008.py';worker.write_text('prospective synthetic worker only\n')
        review=here/'root-source-review.json';write(review,dict(status='SOURCE_ONLY_SYNTHETIC_REVIEW'))
        sources={str(worker):sha(worker),str(review):sha(review)}
        prepared=r.read(r.GPU_PREP);prepared['source_sha256']=sources
        write(gpu_prep,prepared)
        plan=copy.deepcopy(prepared);plan.update(dispatch_admitted=True,default_off=False,
            root_source_admission=dict(path=str(review),sha256=sha(review)))
        write(gpu_plan,plan)
        base=r.read(r.MANIFEST_PREP);base['command']=['/usr/bin/python3',str(worker),'--run','--plan',str(gpu_plan),'--output','{output}']
        base['source_sha256']={**sources,str(gpu_prep):sha(gpu_prep)};write(manifest_prep,base)
        job=copy.deepcopy(base);job.update(dispatch_admitted=True,default_off=False,dispatch_allowed=True,
            source_sha256={**sources,str(gpu_plan):sha(gpu_plan)})
        manifest=here/'actual-manifest.json';write(manifest,job);write(jobpath/'job.json',job)
        inventory=dict(gpus=[dict(uuid='GPU-synthetic-'+str(i)) for i in range(7)])
        write(root/'grpo_workstation_lab/inventory/hardware.json',inventory)
        command=[v.replace('{output}',str(jobpath/'worker')) for v in job['command']]
        receipt=dict(label=jobpath.name,exit_code=0,reason='completed',timed_out=False,wall_seconds=3599.9,command=command,gpus=job['gpus'])
        launch=dict(command=command,gpus=job['gpus'],uuids=[inventory['gpus'][i]['uuid'] for i in (2,3,4,5)],
            environment=dict(CUDA_VISIBLE_DEVICES=','.join(inventory['gpus'][i]['uuid'] for i in (2,3,4,5))),
            cores=list(range(21)),source_sha256=job['source_sha256'],job_sha256=sha(jobpath/'job.json'))
        write(jobpath/'receipt.json',receipt);write(jobpath/'launch.json',launch)
        for name,digest in job['source_sha256'].items():
            (jobpath/'sources').mkdir(exist_ok=True);(jobpath/'sources'/digest).write_bytes(Path(name).read_bytes())
        ns=dict(r.__dict__,ROOT=root,HERE=here,JOB=jobpath,GPU_PLAN=gpu_plan,GPU_PREP=gpu_prep,MANIFEST_PREP=manifest_prep)
        for name in ('pin','archive_gate'):
            value=r.__dict__[name];bound=FunctionType(value.__code__,ns,value.__name__,value.__defaults__,value.__closure__)
            bound.__kwdefaults__=value.__kwdefaults__;ns[name]=bound
        args=dict(GPU_manifest=dict(path=str(manifest),sha256=sha(manifest)),GPU_admitted_plan=dict(path=str(gpu_plan),sha256=sha(gpu_plan)))
        gate=lambda:ns['archive_gate'](args,jobpath)
        check('full_synthetic_exact_v3_archive_admission',gate()==(plan,job,receipt))
        for name,key,value in [('queue_exit_fail','exit_code',1),('queue_timeout_fail','timed_out',True),
            ('queue_overrun_fail','wall_seconds',3600.001),('queue_reason_fail','reason','timeout'),
            ('queue_resource_violation_fail','resource_violation',dict(reason='RSS'))]:
            mutated=dict(receipt,**{key:value});write(jobpath/'receipt.json',mutated);reject(name,gate)
        write(jobpath/'receipt.json',receipt)
        old=launch['environment'];launch['environment']=dict(CUDA_VISIBLE_DEVICES='GPU6');write(jobpath/'launch.json',launch)
        reject('launch_device_mismatch_fail',gate);launch['environment']=old;write(jobpath/'launch.json',launch)
        digest=next(iter(sources.values()));(jobpath/'sources'/digest).write_text('mutated')
        reject('source_archive_mutation_fail',gate)
        result=dict(schema='grpo31_genuine_one_episode_phase_v1',completed=True,error=None,wall_seconds=3499.9,
            original_episode_seconds=1800,planned_group_denominator=6,
            **{k:False for k in ('optimizer_admission','K6_admission','full_cycle_admission','quality_admission','performance_qualified')},
            service_manifests=dict(acting={},summary={}),service_owners=dict(acting={},summary={}),service_launch_monotonic=dict(acting=1.,summary=2.),
            controller_resources=dict(address_space_limit_bytes=4*2**30,peak_RSS_bytes=30*2**20,CPU_affinity=[46],
                service_host_RAM_GiB=128,episode_host_RAM_GiB=4,Docker_host_RAM_GiB=8),
            closures=dict(episode=dict(terminal_observed=True),Docker=dict(reconciled=True),
                acting=dict(private_TMP=dict(created=True,removed=True)),summary=dict(private_TMP=dict(created=True,removed=True))))
        check('complete_phase_scalar_witness_accept',r.complete_result_gate(copy.deepcopy(result))==result)
        for name,section,key,value in [('uncapped_controller_fail','controller_resources','address_space_limit_bytes',-1),
            ('summary_scope_missing_fail',None,'service_owners',dict(acting={})),
            ('controller_RSS_overrun_fail','controller_resources','peak_RSS_bytes',4*2**30+1),
            ('denominator_reduction_fail',None,'planned_group_denominator',1),
            ('fullcycle_promotion_fail',None,'full_cycle_admission',True),
            ('phase_cost_overrun_fail',None,'wall_seconds',3500.001)]:
            changed=copy.deepcopy(result)
            (changed if section is None else changed[section])[key]=value
            reject(name,lambda:r.complete_result_gate(changed))
        changed=copy.deepcopy(result);changed['closures']['Docker']['reconciled']=False
        reject('Docker_closure_fail',lambda:r.complete_result_gate(changed))
        changed=copy.deepcopy(result);changed['closures']['summary']['cleanup_failure']='epoch changed'
        reject('summary_cleanup_failure_retained',lambda:r.complete_result_gate(changed))
    check('no_framework_imports',not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','triton')))
    report=dict(schema='grpo31_genuine_readout_CPU_proof_v1',status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),
        reader=dict(path=str(READER),sha256=sha(READER)),proof_source=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),
        checks=checks,check_count=len(checks),CPU_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,framework_imports=0,
        actual_episode_payload_reads=0,service_launches=0,Docker_calls=0,
        limits='Synthetic archive exercises complete admission path with two small source files and a plan archive; no live service/episode/native-density payload is fabricated or assessed. Original authority/lifetime37+7 proofs are referenced in preparation.')
    target=HERE/'grpo31-genuine-episode-resume-20261008-readout-cpu-proof-v1.json'
    with target.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=report['status'],checks=len(checks),wall_seconds=report['wall_seconds'],peak_RSS_bytes=report['peak_RSS_bytes'])))


if __name__=='__main__':main()
