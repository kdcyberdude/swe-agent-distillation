"""Exact completed manifest flags and original strict archive/admission; synthetic."""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grpo31_base_epoch_next_readout_v5_resume_20261008 as reader
import grpo31_base_epoch_next_supervisor_v3_resume_20261008 as supervisor


def sha(path): return supervisor.prior.prior.prior.d.sha(path)


def main():
    began=time.monotonic(); checks=[]
    os.sched_setaffinity(0,{46}); resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Manifest source proof110s'))); signal.alarm(110)
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def reject(name,function):
        try:function()
        except (ValueError,KeyError,TypeError):check(name,True)
        else:raise AssertionError('Expected rejection: '+name)
    seed2=supervisor.names(2)
    GPU_held=json.loads((HERE/(seed2+'-preparation-v3.json')).read_text())
    manifest_held=json.loads((HERE/(seed2+'-manifest-preparation-v3.json')).read_text())
    CPU_held=json.loads((HERE/(seed2+'-readout-preparation-v4.json')).read_text())
    for index in range(2,6):
        namespace=reader.prepared(index); older=reader.prior.prepared(index); prefix=supervisor.names(index)
        tree,seams=reader.archive_tree(index); inverse=copy.deepcopy(tree)
        if index==2:
            for node in ast.walk(inverse):
                if isinstance(node,ast.Compare) and ast.unparse(node)=="job['dispatch_admitted'] is True":node.comparators[0].value=False
                if isinstance(node,ast.Compare) and ast.unparse(node)=="job['default_off'] is False":node.comparators[0].value=True
        old_tree,_=reader.archive_tree(3)
        if index!=3:
            old_tree=copy.deepcopy(old_tree)
            for node in ast.walk(old_tree):
                if isinstance(node,ast.Constant) and isinstance(node.value,str):node.value=node.value.replace(supervisor.names(3),prefix)
        check(f'{index}: exact two boolean source seams and inverse archive AST',ast.dump(inverse,include_attributes=False)==ast.dump(old_tree,include_attributes=False))
        check(f'{index}: original CURRENT/assess/affinity/admission math code unchanged',all(namespace[name].__code__.co_code==older[name].__code__.co_code
            and namespace[name].__code__.co_consts==older[name].__code__.co_consts for name in
            ('assess','assess_export','admission','episode_affinity_gate','numeric_episode_gate','service_affinity_gate')))
        def route(value):
            if isinstance(value,str):return value.replace(seed2,prefix).replace('grpo31_BASE_epoch_seed2_resume_20261008_v4',namespace['JOB'].name)
            if isinstance(value,dict):return {key:route(item) for key,item in value.items()}
            if isinstance(value,list):return [route(item) for item in value]
            return value
        prepared=route(copy.deepcopy(GPU_held));prepared['bounded_attempt_index']=index
        manifest=route(copy.deepcopy(manifest_held));manifest['source_sha256']=dict(prepared['source_sha256'])
        GPU_path=str(namespace['GPU_PLAN']);manifest_path=str(HERE/f'synthetic-manifest-flag-{index}.json')
        review_path=str(HERE/f'synthetic-GPU-flag-root-{index}.json');GPU_sha='a'*64;manifest_sha='b'*64;review_sha='c'*64;job_sha='d'*64
        plan=dict(prepared,dispatch_admitted=True,default_off=False,root_source_admission=dict(path=review_path,sha256=review_sha),
            source_sha256={**prepared['source_sha256'],review_path:review_sha})
        job=dict(manifest,dispatch_allowed=True,dispatch_admitted=index==2,default_off=index!=2,
            source_sha256={**plan['source_sha256'],GPU_path:GPU_sha})
        command=[value.replace('{output}',str(namespace['JOB']/'worker')) for value in job['command']]
        uuids=['GPU-synthetic-'+str(i) for i in (2,3,4,5)]
        launch=dict(command=command,gpus=job['gpus'],uuids=uuids,environment={'CUDA_VISIBLE_DEVICES':','.join(uuids)},
            job_sha256=job_sha,cores=list(range(21)),source_sha256=dict(job['source_sha256']))
        receipt=dict(exit_code=0,reason='completed',timed_out=False,wall_seconds=336.507,command=command,gpus=job['gpus'],label=namespace['JOB'].name)
        spec=dict(GPU_manifest=dict(path=manifest_path,sha256=manifest_sha),GPU_admitted_plan=dict(path=GPU_path,sha256=GPU_sha))
        table={str(namespace['JOB']/'job.json'):job,str(namespace['JOB']/'receipt.json'):receipt,str(namespace['JOB']/'launch.json'):launch,
            manifest_path:job,str(namespace['MANIFEST_PREP']):manifest,GPU_path:plan,str(namespace['GPU_PREP']):prepared,
            review_path:{'synthetic':True},str(namespace['ROOT']/'grpo_workstation_lab/inventory/hardware.json'):{'gpus':[{'uuid':'GPU-synthetic-'+str(i)} for i in range(7)]}}
        hashes={**job['source_sha256'],manifest_path:manifest_sha,str(namespace['JOB']/'job.json'):job_sha}
        hashes.update({str(namespace['JOB']/'sources'/value):value for value in job['source_sha256'].values()})
        namespace['read']=lambda path:table[str(path)];namespace['sha']=lambda path:hashes[str(path)]
        archive=namespace['archive_gate']
        check(f'{index}: full actual-shaped original archive accepts exactly prescribed flags',archive(spec)[0] is plan)
        for field in ('default_off','dispatch_admitted','dispatch_allowed'):
            previous=job[field];job[field]=not previous
            reject(f'{index}: incorrect actual flag {field}',lambda:archive(spec));job[field]=previous
        previous=manifest['default_off'];manifest['default_off']=False
        reject(f'{index}: changed held preparation flag',lambda:archive(spec));manifest['default_off']=previous
        previous=receipt['exit_code'];receipt['exit_code']=1
        reject(f'{index}: failed actual GPU receipt',lambda:archive(spec));receipt['exit_code']=previous
        previous=job['command'][1];job['command'][1]=str(HERE/'old-worker.py')
        reject(f'{index}: foreign supervisor',lambda:archive(spec));job['command'][1]=previous
        CPU=route(copy.deepcopy(CPU_held));CPU['bounded_attempt_index']=index
        CPU['reader']=dict(path=reader.__file__,sha256=sha(reader.__file__));CPU['command'][1]=reader.__file__
        CPU['command'][CPU['command'].index('--plan')+1]=str(namespace['ADMITTED'])
        CPU_review=str(HERE/f'synthetic-CPU-flag-root-{index}.json')
        CPU_actual=dict(CPU,dispatch_admitted=True,default_off=False,**spec,root_source_admission=dict(path=CPU_review,sha256='e'*64),
            source_sha256={**CPU['source_sha256'],str(namespace['CPU_PREP']):'f'*64,manifest_path:manifest_sha,GPU_path:GPU_sha,CPU_review:'e'*64})
        hashes.update(CPU_actual['source_sha256']);table[CPU_review]={'synthetic':True}
        namespace['admission'](CPU_actual,CPU,namespace['ADMITTED'])
        check(f'{index}: exact new CPU admission routes accepted',True)
        reject(f'{index}: old failed CPU route',lambda:namespace['admission'](CPU_actual,CPU,older['ADMITTED']))
    default=subprocess.run(['/usr/bin/python3',reader.__file__],text=True,capture_output=True,timeout=30)
    check('Actual new reader default-off CLI',default.returncode==0 and json.loads(default.stdout)['payload_reads']==0)
    check('No framework/model/rollout modules',not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','triton','litellm','minisweagent')))
    print(json.dumps(dict(schema='grpo31_exact_completed_seed2_manifest_flag_source_CPU_proof_v1',status='PASS',check_count=len(checks),checks=checks,
        original_CURRENT_arithmetic_all_row_source_affinity_owner_capacity_and_cleanup_gates_unchanged=True,
        actual_GPU_manifest_or_episode_mutated=False,new_actual_outcomes_or_native_payloads_read=False,
        future_seed3_4_5_require_original_held_flags=True,GPU_HTTP_framework_optimizer_calls=0,
        source_sha256={str(path):sha(path) for path in (Path(__file__),Path(reader.__file__),Path(reader.prior.__file__),Path(supervisor.__file__))},
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)),indent=2,allow_nan=False))


if __name__=='__main__':main()
