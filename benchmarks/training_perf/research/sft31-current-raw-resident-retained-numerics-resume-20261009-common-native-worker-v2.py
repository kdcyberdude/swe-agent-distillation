"""Default-off terminal-only common-native scorer; zero learner updates."""
import argparse
import ast
import ctypes
from datetime import timedelta
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from contextlib import contextmanager

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='sft31-current-raw-resident-retained-numerics-resume-20261009-'
PREP=HERE/(PREFIX+'common-native-preparation-v2.json')
AP=HERE/(PREFIX+'common-native-admitted-plan-v2.json')


def require(ok,message):
    if not ok:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,data):
    with Path(path).open('x') as stream:json.dump(data,stream,indent=2,allow_nan=False);stream.write('\n')


def admission(path):
    require(Path(path).resolve()==AP,'Exact root-admitted terminal scorer plan')
    prep,plan=read(PREP),read(path)
    require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True,'Explicit immutable source/resource admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256')),'Protected masks,states,native arithmetic,quality policy and resources')
    root=plan['root_source_admission']
    require(plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),root['path']:root['sha256']},'Exact admitted source closure')
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Pinned source changed: '+name)
    gate=read(plan['retained_diagnostic']['path']);receipt=read(plan['retained_CPU_receipt']['path'])
    require(gate['status']=='RETAINED_NATIVE_RELATIVE_GRADIENT_STATE_DIAGNOSTICS_FINITE_STRUCTURAL_GATES_PASS_QUALITY_HELD'
            and gate['structural_gates_passed'] is True and gate['tensor_pairs_compared']==6820
            and all(gate[k] is False for k in ('numerical_qualified','fresh_pilot_training_quality_qualified','performance_qualified','automatic_promotion')),
            'Actual closed structural diagnostic; no numerical or quality inheritance')
    require(receipt['exit_code']==0 and receipt['timed_out'] is False and receipt['result']==plan['retained_diagnostic']
            and receipt['admission']==plan['retained_CPU_admission'] and receipt['command']==plan['retained_CPU_command']
            and receipt['started_utc']<receipt['finished_utc'],'Actual direct closed CPU gate provenance')
    require(all(gate['evidence_payload_SHA256'][item['path']]==item['sha256'] for item in plan['terminal_adapters'].values()),'Actual retained terminal adapter hashes')
    require(plan['endpoint_updates']=={'control':0,'candidate':0} and plan['score_order']==['control','candidate'], 'Two saved terminal states; no new training')
    return plan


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
    require(mode=='candidate' and parent>1 and ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)==0 and os.getppid()==parent,'Rank parent-death binding and single shared scorer child')
    rank=int(os.environ['LOCAL_RANK']);fields=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
    write(output/f'rank{rank}.boot.json',{'token':config['token'],'rank':rank,'pid':os.getpid(),'pgid':os.getpgrp(),'proc_start_ticks':int(fields[19])})
    lease=queued_leases(output,plan,AP,mode)
    require(int(os.environ['WORLD_SIZE'])==6 and os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')==plan['GPU_UUIDs']
            and len(os.sched_getaffinity(0))==24,'Original six-GPU allocation and CPU affinity')
    sys.path[:0]=[str(ROOT/'grpo_workstation_lab/adapters'),str(ROOT/'benchmarks/gpu_setup'),str(ROOT/'benchmarks'),str(HERE.parent)]
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor,Shard
    from safetensors import safe_open
    require(torch.__version__==plan['framework']['torch_version'] and torch.version.git_version==plan['framework']['torch_git']
            and torch.version.cuda==plan['framework']['cuda_version'],'Pinned original framework')
    torch.set_num_threads(4);torch.manual_seed(7);torch.cuda.set_device(rank)
    actual_uuid="GPU-"+str(torch.cuda.get_device_properties(rank).uuid).removeprefix("GPU-")
    require(actual_uuid==plan['GPU_UUIDs'][rank] and list(torch.cuda.get_device_capability(rank))==plan['capabilities'][rank],'Actual UUID/capability; GPU6 excluded')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    cap=(plan['budget']['GPU_memory_MiB'][str(rank)]-plan['budget']['allocator_reserve_MiB'])*2**20
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(rank).total_memory,rank)
    initial_allocated=torch.cuda.memory_allocated(rank);policy=None;native=None;parameters={};parameter=None;target=None;local=None;host=None;prepared=None
    result={'rank':rank,'actual_UUID':actual_uuid,'capability':plan['capabilities'][rank],'source_sha256':plan['source_sha256'],'plan_sha256':sha(AP),
            'actual_ancestor_lease':lease,'training_updates':0,'optimizer_constructed':False,'backward_calls':0,'scoring_states':{},'initial_allocated_bytes':initial_allocated,
            'numerical_qualified':False,'fresh_pilot_training_quality_qualified':False,'broader_quality_qualified':False,'performance_qualified':False}
    try:
        dist.init_process_group('nccl',timeout=timedelta(seconds=180))
        import qat_bf16_recomputed_policy_v1 as original
        import qat_bf16_recomputed_policy_v25 as factory
        import qat_full_update as old
        import qat_actor_native_marlin_linear_v4 as native
        import sft31_row_first_loader_facade_resume_20261009_v1 as loader
        from research.sft_quality_nll_v1 import score_local,aggregate_nll,validate_fixture
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from gemma_tiled_efficient_training_v8 import NAME,tiled_attention_forward
        native.disable_native_marlin_cpu_mirror();native.enable_native_marlin_cpu_input_layout_cache()
        base=Path(plan['base']);selected=loader.setup(original,factory)
        policy=selected.make_policy(base)
        policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        policy,mesh=selected.init_policy(policy,base)
        projections=[m for m in policy.modules() if hasattr(m,'_actor_native_marlin_spec')];managed=set()
        for m in [*policy.text_model.layers,policy]:
            for group in m._get_fsdp_state()._fsdp_param_groups:
                managed.update((id(p._module_info.module),p._module_info.param_name) for p in group.fsdp_params)
        require(len(projections)==410 and sum((id(m),'weight') in managed for m in projections)==410
                and mesh.size()==6 and policy.lm_head.weight is policy.text_model.embed_tokens.weight,'Original managed410 native projections and tied head')
        del projections,managed,m,group
        parameters={name:p for name,p in policy.named_parameters() if p.requires_grad}
        require(len(parameters)==220 and all(name.endswith(('lora_A.weight','lora_B.weight')) for name in parameters),'Exactly original220 LoRA tensors')
        identities={name:id(p) for name,p in parameters.items()};old.assert_frozen_base(policy)
        fixture=read(plan['fixture']['path']);examples=validate_fixture(fixture)
        require(len(examples)==44 and fixture['global_input_tokens']==74311 and fixture['global_target_tokens']==2850
                and fixture['tokens_and_masks_sha256']==plan['fixture']['tokens_and_masks_sha256']
                and max(map(lambda e:len(e['input_ids']),examples))==3102,'Exact original holdout44/masks/context')
        training=read(plan['training_fixture']['path']);training_sources=[e['source'] for batch in training['batches'] for e in batch['examples']]
        require(not any({e[k] for e in training_sources}&{e['source'][k] for e in examples} for k in ('instance_id','repo')),'Original heldout instances and repositories disjoint from training')
        eager=gemma.eager_attention_forward
        @contextmanager
        def common_native_attention():
            require(gemma.eager_attention_forward is eager and policy.config._attn_implementation==NAME==plan['original_factory_attention_backend']
                    and ALL_ATTENTION_FUNCTIONS[NAME] is tiled_attention_forward,'Unchanged shared original factory attention/scorer')
            yield
            require(gemma.eager_attention_forward is eager,'Native attention identity preserved')
        def reshard_native_policy():
            policy.reshard()
            for layer in policy.text_model.layers:layer.reshard()
            actual={name:id(p) for name,p in policy.named_parameters() if p.requires_grad}
            require(actual==identities,'Original named sharded adapter objects restored before loading/scoring')
        for label in plan['score_order']:
            reshard_native_policy()
            item=plan['terminal_adapters'][label]
            require(sha(item['path'])==item['sha256'],'Exact retained full terminal adapter bytes')
            joined=[]
            with safe_open(item['path'],framework='pt',device='cpu') as saved,torch.no_grad():
                require(set(saved.keys())==set(parameters),'Exact220 logical saved adapter names')
                for name,parameter in parameters.items():
                    host=saved.get_tensor(name);target=parameter.to_local()
                    require(isinstance(parameter,DTensor) and parameter.device_mesh.size()==6 and len(parameter.placements)==1
                            and isinstance(parameter.placements[0],Shard) and parameter.placements[0].dim==0
                            and host.dtype==torch.bfloat16 and tuple(host.shape)==tuple(parameter.shape) and bool(torch.isfinite(host).all()),'Saved BF16 adapter shape and actual original sharding')
                    chunk=(host.shape[0]+5)//6;begin=min(host.shape[0],rank*chunk);end=min(host.shape[0],begin+chunk)
                    local=host[begin:end].contiguous()
                    require(tuple(local.shape)==tuple(target.shape),'Exact logical-to-local saved adapter slice')
                    prepared=DTensor.from_local(local.to(device=target.device),parameter.device_mesh,parameter.placements,
                                               run_check=False,shape=parameter.shape,stride=parameter.stride())
                    parameter.copy_(prepared)
                    copied=hashlib.sha256(parameter.to_local().detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                    expected=hashlib.sha256(local.view(torch.uint8).numpy().tobytes()).hexdigest()
                    require(copied==expected and id(parameter)==identities[name] and parameter.grad is None,'Exact copied adapter bytes; original objects and no gradients')
                    joined.append({'name':name,'global_shape':list(host.shape),'local_shape':list(local.shape),'row_range':[begin,end],'local_sha256':copied})
                    host=local=target=prepared=None
            native.clear_native_marlin_caches();old.assert_frozen_base(policy);dist.barrier();torch.cuda.synchronize()
            began=time.monotonic()
            records=score_local(policy,fixture,hidden=lambda ids:policy(ids.unsqueeze(0)).squeeze(0),head=policy.lm_head,config=policy.config,
                                device=torch.device('cuda',rank),native_context=common_native_attention,rank=rank,world_size=6,optimizer=None,
                                accelerator_rng_context=lambda:torch.random.fork_rng(devices=[rank]))
            torch.cuda.synchronize();dist.barrier()
            reshard_native_policy()
            old.assert_frozen_base(policy)
            require(all(p.grad is None and id(p)==identities[name] for name,p in parameters.items())
                    and policy.lm_head.weight is policy.text_model.embed_tokens.weight,'No updates/gradients; adapter and head aliases preserved')
            item_result={'rank':rank,'records':records,'adapter':item,'loaded_adapter_local_joins':joined,'forward_rows':len(records),
                         'wall_seconds':time.monotonic()-began,'no_training_updates':True,'scorer_state_restored':True}
            items=[None]*6;dist.all_gather_object(items,item_result)
            result['scoring_states'][label]={'adapter':item,'local_join_count':len(joined),'forward_rows':len(records),'score_state_restored':True}
            if rank==0:
                score=aggregate_nll([row for r in items for row in r['records']],fixture,world_size=6)
                require((score['real_examples'],score['physical_forward_calls'],score['padding_forward_calls'],score['input_tokens'],score['target_tokens'])==(44,48,4,74311,2850),'Original global score counts')
                write(output/f'common-native-{label}.json',{'score':score,'per_rank':items,'fixture':plan['fixture'],'adapter':item,
                      'training_updates':0,'optimizer_constructed':False,'quality_qualified':False,'scope':'Terminal-only saved adapters on one shared original native policy; pending original paired pilot analysis.'})
            native.clear_native_marlin_caches()
        result['status']='TERMINAL_ONLY_COMMON_NATIVE_SCORE_COMPLETED_PENDING_CPU_PILOT_QUALIFICATION'
        result['managed_native_projections']=410;result['LoRA_tensors']=220;result['head_tied']=True
        result['peak_allocated_bytes']=torch.cuda.max_memory_allocated(rank)
        require(result['peak_allocated_bytes']<=cap,'Original allocator cap')
    except BaseException as error:
        result['status']='UNQUALIFIED_COMMON_NATIVE_SCORER_FAILURE';result['error']=type(error).__name__+': '+str(error)
        raise
    finally:
        parameters.clear();parameter=target=local=host=prepared=None;policy=None;selected=None;gc.collect()
        if native is not None:native.clear_native_marlin_caches()
        if dist.is_initialized():dist.destroy_process_group()
        torch._C._cuda_clearCublasWorkspaces();torch.cuda.synchronize();torch.cuda.empty_cache()
        result['final_allocated_bytes']=torch.cuda.memory_allocated(rank)
        result['allocator_baseline_restored']=result['final_allocated_bytes']==initial_allocated
        write(output/f'common-native-saved-quality-rank{rank}.json',result)
        require(result['allocator_baseline_restored'],'Original exact owned allocator cleanup baseline')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path)
    p.add_argument('--mode',choices=['candidate']);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Whole rank600s including source/import/init/score/cleanup')))
    signal.alarm(600)
    try:
        require(a.plan==AP and a.mode and a.output,'Exact held scorer route');run(a.mode,a.output)
    finally:signal.alarm(0)


if __name__=='__main__':main()
