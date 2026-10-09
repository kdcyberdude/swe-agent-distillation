"""Original cached6 training; candidate changes only its frozen initializer."""
import argparse
import ast
import ctypes
import hashlib
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import FunctionType

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREP=HERE/'sft31-row-only-cached6-isolated-perf-resume-20261009-preparation-v1.json'
AP=HERE/'sft31-row-only-cached6-isolated-perf-resume-20261009-admitted-plan-v1.json'
BEFORE='        policy, _ = factory.init_policy(policy, base)'
AFTER='        policy, _ = _row_only_init_policy(factory, policy, base)'
MODES=('candidate','control')


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,data):
    with Path(path).open('x') as stream:json.dump(data,stream,indent=2,allow_nan=False);stream.write('\n')


def admission(path):
    require(Path(path).resolve()==AP,'Exact cached6 initializer-only root plan')
    prep,plan=read(PREP),read(path)
    require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True,'Explicit immutable preparation admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256')),'Protected schedule/objective/quality/cache/resources')
    root=plan['root_source_admission']
    require(plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),root['path']:root['sha256']},'Exact root source closure')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Frozen cached6 source changed: '+path)
    require(plan['endpoint_updates']=={'control':6,'candidate':6} and plan['worker_arguments_by_arm']['control']==plan['worker_arguments_by_arm']['candidate'],
            'Exactly the same original six-update workload')
    return plan


def initializer_only_source(source):
    require(source.count(BEFORE)==1 and AFTER not in source,'Unique original cached6 initializer call')
    candidate=source.replace(BEFORE,AFTER,1)
    require(candidate.replace(AFTER,BEFORE,1)==source,'Entire training source inverse; only initializer route differs')
    ast.parse(candidate);return candidate


def load_prior():
    import sft31_time_to_equivalent_quality_resume_20261008_worker_v1 as prior
    return prior


def route_main_source(source):
    before="    namespace={'__name__':'__main__','__file__':str(ROOT/'benchmarks/training_perf/sft.py')}"
    after=before+"\n    namespace['_row_only_init_policy']=_row_only_init_policy"
    require(source.count(before)==1 and after not in source,'Unique old control wrapper namespace seam')
    changed=source.replace(before,after,1)
    require(changed.replace(after,before,1)==source,'Full original control wrapper inverse')
    before_flag='fresh_initial_and_final_NLL=True,'
    after_flag="fresh_initial_and_final_NLL=('--quality-inputs' in argv),"
    require(changed.count(before_flag)==1 and after_flag not in changed,'Unique fresh-NLL metadata seam')
    changed=changed.replace(before_flag,after_flag,1)
    require(changed.replace(after_flag,before_flag,1)==source.replace(before,after,1),'Whole wrapper inverse; only namespace and NLL metadata differ')
    ast.parse(changed);return changed


def queued_leases(output,plan,plan_path,mode):
    sys.path.insert(0,str(HERE.parent))
    from e2b_sft_critical_path_profile_lease_resume_20261008 import ancestor_lock_witness
    from gpu_queue import LAB,UUIDS
    output=Path(output).resolve();config=read(output/'config.json')
    require(config['mode']==mode and config['uuids']==plan['GPU_UUIDs'] and config['outer_plan_sha256']==sha(plan_path), 'Exact atomic pair child configuration')
    began=time.monotonic()
    while not (output/'launch.json').exists() and time.monotonic()-began<3:time.sleep(.02)
    launch=read(output/'launch.json')
    command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
             str(Path(__file__).resolve()),'--run','--plan',str(AP),'--mode',mode,'--output',str(output)]
    require(launch['command']==command and launch['outer_plan_sha256']==sha(AP),'Exact original-resource six-rank child argv')
    wanted={str(LAB/'lease.lock'):'READ',**{str(LAB/'gpu-leases'/f'{UUIDS[i]}.lock'):'WRITE' for i in range(6)}}
    witness=ancestor_lock_witness(launch,command,wanted)
    outer=Path(config['outer_job']);root_launch=read(outer/'launch.json');job=read(outer/'job.json')
    require(sha(outer/'job.json')==root_launch['job_sha256'] and root_launch['gpus']==job['gpus']==list(range(6))
            and root_launch['uuids']==plan['GPU_UUIDs'] and root_launch['pid']==launch['controller_pid']
            and job['source_sha256']==root_launch['source_sha256']=={**plan['source_sha256'],str(AP):sha(AP)},'Actual outer atomic lease/source closure')
    from pm_sft_controller_v1 import descendant
    require(descendant(launch['pid'],root_launch['pid']),'Child torchrun belongs to actual queued pair controller')
    return {**witness,'outer_launch_sha256':sha(outer/'launch.json'),'outer_job_sha256':sha(outer/'job.json'),
            'inner_launch_sha256':sha(output/'launch.json'),'source_closure_exact':True,
            'ownership_scope':'Canonical seven already-held OFD FLOCKs on direct child torchrun; same atomic outer pair lease. No nested acquisition.'}


def run(mode,output):
    plan=admission(AP);config=read(output/'config.json');parent=os.getppid()
    require(parent>1 and ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)==0 and os.getppid()==parent,'Rank parent-death binding')
    rank=int(os.environ['LOCAL_RANK']);fields=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
    write(output/f'rank{rank}.boot.json',{'token':config['token'],'rank':rank,'pid':os.getpid(),'pgid':os.getpgrp(),'proc_start_ticks':int(fields[19])})
    prior=load_prior()
    def row_only_init(factory,policy,base):
        require(mode=='candidate','Row-only constructor is candidate-only')
        import qat_bf16_recomputed_policy_v1 as original
        import sft31_row_first_loader_facade_resume_20261009_v1 as loader
        selected=loader.setup(original,factory)
        policy,mesh=selected.init_policy(policy,base)
        projections=[m for m in policy.modules() if hasattr(m,'_actor_native_marlin_spec')]
        managed=set()
        for m in [*policy.text_model.layers,policy]:
            for group in m._get_fsdp_state()._fsdp_param_groups:
                managed.update((id(p._module_info.module),p._module_info.param_name) for p in group.fsdp_params)
        require(len(projections)==410 and sum((id(m),'weight') in managed for m in projections)==410
                and policy.lm_head.weight is policy.text_model.embed_tokens.weight and mesh.size()==6,
                'Original full-model forward/backward FSDP ownership and tied-head alias')
        write(output/f'row-only-initializer-rank{rank}.json',{'initializer_only':True,'managed_frozen_projections':410,'seed':7,
              'loader_source_sha256':sha(loader.__file__),'earned_full_state_proof':plan['earned_initializer_state_proof'],
              'no_additional_state_D2H':True,'full_training_qualified':False})
        return policy,mesh
    globals_={**vars(prior),'__file__':str(Path(__file__).resolve()),'PREP':PREP,'ADMITTED':AP,
              'ENDPOINTS':{'control':6,'candidate':6},'admission':admission,'queued_leases':queued_leases,
              'instrument_source':initializer_only_source,'_row_only_init_policy':row_only_init}
    source=route_main_source(inspect.getsource(prior.main));tree=ast.parse(source)
    exec(compile(tree,str(Path(__file__).resolve())+':original_cached6_wrapper_inverse','exec'),globals_)
    globals_['main']()


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path)
    p.add_argument('--mode',choices=MODES);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(a.plan==AP and a.mode and a.output,'Exact held rank route');run(a.mode,a.output)


if __name__=='__main__':main()
