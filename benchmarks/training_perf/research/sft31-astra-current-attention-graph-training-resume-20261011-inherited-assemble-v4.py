"""Create-only root numerical AP/MF assembly; no queue dispatch or GPU action."""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-astra-reverse-prefetch-resume-20261011-'
ENTRY=Path(__file__).resolve()
PREP=HERE/(PREFIX+'preparation-v2.json')

def require(value,message):
    if not value:raise ValueError(message)

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def write(path,value):
    encoded=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    require(len(encoded)<=2*2**20,'2MiB assembly metadata cap')
    with Path(path).open('xb') as handle:handle.write(encoded)

def construct(prep,earned,arm,refs,worker):
    require(arm == 'candidate' and set(refs)=={'root_source_review','root_cost','current_authority'},
        'One exact arm and separately issued root refs')
    require(prep['default_off'] and not prep['dispatch_allowed'] and prep['cost']==worker.COST
        and prep['qualification']==worker.QUALIFICATION,'Held exact capture V2 resource and qualification contract')
    review=worker.pinned(refs['root_source_review'])
    require(review['source_review_passed'] is True and review['blockers']==[] and review['all_qualification_held'] is True
        and review['reviewed_source_sha256']==prep['source_sha256'],'Actual published complete controller/capture/root-helper map')
    plan=deepcopy(earned)
    plan['budget']=worker.bounded_budget(earned['budget'])
    plan.update(schema='sft31_root_admitted_numerical_capture_v1',job_label=prep['arms'][arm]['job_label'],
        numerical_capture=dict(contract=prep['capture_contract'],**refs))
    plan['source_sha256']={**earned['source_sha256'],**prep['owned_source_sha256'],
        str(PREP):worker.sha(PREP),**{ref['path']:ref['sha256'] for ref in refs.values()}}
    changed={'schema','job_label','source_sha256','numerical_capture','budget'}
    require(set(plan)==set(earned)|{'numerical_capture'} and all(plan[key]==value for key,value in earned.items() if key not in changed),
        'Only explicit numerical endpoint/source/identity envelope; original math/objective/Adam preserved')
    return plan

def manifest(plan,arm,worker):
    ap=worker.APS[arm]
    return dict(label=plan['job_label'],kind='diagnostic',diagnostic_timing=True,
        environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v2.py')),
            '--run','--plan',str(ap),'--output','{output}'],
        gpus=list(range(6)),cpu_threads=24,worker_threads=4,max_ram_gib=180,
        timeout_seconds=plan['budget']['queue_seconds'],max_gpu_memory_mib=plan['budget']['GPU_memory_MiB'],
        source_sha256={**plan['source_sha256'],str(ap):worker.sha(ap)},
        decision='Check current-route reverse raw prefetch on original warm/reset/Adam1 with compact terminal finite metadata. '+
            arm+' arm only; Same-input FP32 operation localization is a later separately admitted CPU/GPU decision. No performance/fit/quality promotion.')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--arm',choices=('control','candidate'));parser.add_argument('--inputs',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"queue_GPU_calls":0}');return
    require(args.arm and args.inputs and args.inputs.is_absolute(),'Explicit root arm and absolute separately issued input refs')
    worker=load(HERE/(PREFIX+'worker-v2.py'),'exact_root_numerical_V2_binding')
    prep=worker.metadata(PREP);inputs=worker.metadata(args.inputs)
    require(inputs['schema']=='sft31_root_numerical_dispatch_inputs_v1' and inputs['arm']==args.arm,
        'Exact root input schema/arm')
    refs=inputs['refs'];base=worker.provider(prep,args.arm)
    base_ref=prep['arms'][args.arm]['AP'];worker.pinned(base_ref)
    earned=base.admission(Path(base_ref['path']))
    # Capture V2 performs the complete cost/current-authority gate on the emitted AP.
    plan=construct(prep,earned,args.arm,refs,worker)
    ap=worker.APS[args.arm]
    mf=HERE/(PREFIX+'queue-manifest-'+args.arm+'-v2.json')
    receipt=HERE/(PREFIX+'actual-admission-'+args.arm+'-v2.json')
    require(all(not path.exists() for path in (ap,mf,receipt)),'All canonical arm outputs create-only')
    write(ap,plan)
    actual_arm,actual_plan,_,_=worker.admission(ap,prep,base)
    require(actual_arm==args.arm and actual_plan==plan,'Emitted plan passes the actual immutable capture admission')
    job=manifest(plan,args.arm,worker)
    require(job.get('environment')=={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},'Exact inherited pre-CUDA centered workspace')
    queue=load(HERE.parent/'gpu_queue.py','pure_original_queue_manifest_validation')
    queue.validate(job)
    write(mf,job)
    write(receipt,dict(schema='sft31_root_numerical_capture_actual_admission_v1',passed=True,arm=args.arm,
        AP=dict(path=str(ap),bytes=Path(ap).stat().st_size,sha256=worker.sha(ap)),
        MF=dict(path=str(mf),bytes=Path(mf).stat().st_size,sha256=worker.sha(mf)),
        source_count=len(plan['source_sha256']),qualification=worker.QUALIFICATION,
        source_only=True,queue_dispatch=False,actual_capture=False))
    print(json.dumps({'passed':True,'arm':args.arm,'source_count':len(plan['source_sha256'])}))

if __name__=='__main__':main()
