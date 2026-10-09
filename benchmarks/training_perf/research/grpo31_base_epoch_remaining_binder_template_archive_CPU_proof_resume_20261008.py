"""Synthetic full archive/CPU admission for the concrete repaired seed3 packet."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_base_epoch_next_readout_v6_resume_20261008 as reader
import grpo31_base_epoch_next_supervisor_v4_resume_20261008 as supervisor


def main():
    began=time.monotonic();checks=[]
    os.sched_setaffinity(0,{46});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Source archive proof110s')));signal.alarm(110)
    def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def reject(name,function):
        try:function()
        except (ValueError,KeyError,TypeError):check(name,True)
        else:raise AssertionError('Expected rejection: '+name)
    n=reader.prepared(3);old=reader.prior.prepared(3)
    gpu=json.loads(n['GPU_PREP'].read_text());mf=json.loads(n['MANIFEST_PREP'].read_text());cpu=json.loads(n['CPU_PREP'].read_text())
    supervisor.prepared(3)['partial_gate'](gpu)
    check('Concrete real root-admitted prefix3 gate accepted',True)
    check('Concrete template-v2 paths and held flags',all(x['path'].endswith('service-template-held-v2.json') for x in gpu['service_templates'].values())
        and mf['default_off'] is True and mf['dispatch_admitted'] is False and mf['label']==n['JOB'].name)
    gpu_path=str(n['GPU_PLAN']);manifest_path=str(HERE/'synthetic-template-manifest-v5.json')
    review_path=str(HERE/'synthetic-template-GPU-root-v5.json');gpu_sha='a'*64;manifest_sha='b'*64;review_sha='c'*64;job_sha='d'*64
    plan=dict(gpu,dispatch_admitted=True,default_off=False,root_source_admission={'path':review_path,'sha256':review_sha},
        source_sha256={**gpu['source_sha256'],str(n['GPU_PREP']):sha(n['GPU_PREP']),review_path:review_sha})
    job=dict(mf,dispatch_allowed=True,source_sha256={**plan['source_sha256'],gpu_path:gpu_sha})
    command=[x.replace('{output}',str(n['JOB']/'worker')) for x in job['command']]
    uuids=['GPU-synthetic-'+str(i) for i in (2,3,4,5)]
    launch=dict(command=command,gpus=job['gpus'],uuids=uuids,environment={'CUDA_VISIBLE_DEVICES':','.join(uuids)},
        job_sha256=job_sha,cores=list(range(21)),source_sha256=dict(job['source_sha256']))
    receipt=dict(exit_code=0,reason='completed',timed_out=False,wall_seconds=336.507,command=command,gpus=job['gpus'],label=n['JOB'].name)
    spec={'GPU_manifest':{'path':manifest_path,'sha256':manifest_sha},'GPU_admitted_plan':{'path':gpu_path,'sha256':gpu_sha}}
    table={str(n['JOB']/'job.json'):job,str(n['JOB']/'receipt.json'):receipt,str(n['JOB']/'launch.json'):launch,
        manifest_path:job,str(n['MANIFEST_PREP']):mf,gpu_path:plan,str(n['GPU_PREP']):gpu,review_path:{'synthetic':True},
        str(n['ROOT']/'grpo_workstation_lab/inventory/hardware.json'):{'gpus':[{'uuid':'GPU-synthetic-'+str(i)} for i in range(7)]}}
    hashes={**job['source_sha256'],manifest_path:manifest_sha,str(n['JOB']/'job.json'):job_sha}
    hashes.update({str(n['JOB']/'sources'/value):value for value in job['source_sha256'].values()})
    n['read']=lambda path:table[str(path)];n['sha']=lambda path:hashes[str(path)]
    check('Full original archive accepts actual-shaped fresh seed3_v5 metadata',n['archive_gate'](spec)[0] is plan)
    for field in ('default_off','dispatch_admitted','dispatch_allowed'):
        value=job[field];job[field]=not value
        reject('Foreign queued manifest flag '+field,lambda:n['archive_gate'](spec));job[field]=value
    value=job['command'][1];job['command'][1]=str(HERE/'grpo31_base_epoch_next_supervisor_v3_resume_20261008.py')
    reject('Old failed supervisor filename',lambda:n['archive_gate'](spec));job['command'][1]=value
    value=receipt['exit_code'];receipt['exit_code']=1
    reject('Failed episode receipt',lambda:n['archive_gate'](spec));receipt['exit_code']=value
    value=plan['service_templates'];plan['service_templates']=copy.deepcopy(value)
    plan['service_templates']['acting']['path']=plan['service_templates']['acting']['path'].replace('-held-v2','-held-v1')
    reject('Actual plan substituted old template metadata',lambda:n['archive_gate'](spec));plan['service_templates']=value
    root_cpu=str(HERE/'synthetic-template-CPU-root-v7.json')
    cpu_actual=dict(cpu,dispatch_admitted=True,default_off=False,**spec,root_source_admission={'path':root_cpu,'sha256':'e'*64},
        source_sha256={**cpu['source_sha256'],str(n['CPU_PREP']):sha(n['CPU_PREP']),manifest_path:manifest_sha,gpu_path:gpu_sha,root_cpu:'e'*64})
    hashes.update(cpu_actual['source_sha256']);table[root_cpu]={'synthetic':True}
    n['admission'](cpu_actual,cpu,n['ADMITTED'])
    check('Full original CPU admission accepts prospective v7/new reader/job routes',True)
    reject('Old failed CPU admitted-v6 route',lambda:n['admission'](cpu_actual,cpu,old['ADMITTED']))
    altered=copy.deepcopy(cpu_actual);altered['command'][-1]=altered['command'][-1].replace('-result-v3','-result-v2')
    reject('Old output route changed after prospective preparation',lambda:n['admission'](altered,cpu,n['ADMITTED']))
    check('Original reader arithmetic and all strict helper bytecodes unchanged',all(n[key].__code__.co_code==old[key].__code__.co_code
        and n[key].__code__.co_consts==old[key].__code__.co_consts for key in
        ('assess','assess_export','admission','episode_affinity_gate','numeric_episode_gate','service_affinity_gate')))
    check('No framework/model/rollout modules',not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','triton','litellm','minisweagent')))
    paths=[Path(__file__),Path(reader.__file__),Path(supervisor.__file__),n['GPU_PREP'],n['MANIFEST_PREP'],n['CPU_PREP']]
    print(json.dumps(dict(schema='grpo31_seed3_exact_templates_actual_shaped_archive_CPU_proof_v1',status='PASS',check_count=len(checks),checks=checks,
        completed_episode_or_native_payload_read=False,synthetic_archive=True,actual_root_partial_gate=True,
        GPU_HTTP_framework_optimizer_calls=0,source_sha256={str(path):sha(path) for path in paths},
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)),indent=2,allow_nan=False))


if __name__=='__main__':main()
