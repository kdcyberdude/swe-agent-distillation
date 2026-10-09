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
PREFIX='sft31-current-replica-common-native-pilot-resume-20261010-'
PREP=HERE/(PREFIX+'preparation-v2.json')
AP=HERE/(PREFIX+'admitted-plan-v2.json')


def require(ok,message):
    if not ok:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,data):
    with Path(path).open('x') as stream:json.dump(data,stream,indent=2,allow_nan=False);stream.write('\n')


def pinned_json(item):
    require(isinstance(item,dict) and set(item)=={'path','bytes','sha256'} and isinstance(item['bytes'],int)
            and 0<item['bytes']<=16*2**20 and len(item['sha256'])==64,'Complete bounded immutable metadata pin')
    require(Path(item['path']).is_file() and Path(item['path']).stat().st_size==item['bytes']
            and sha(item['path'])==item['sha256'],'Actual pinned metadata changed or missing')
    return read(item['path'])


def terminal_integrity(gate,item,geometry):
    require(gate['terminal']==item and gate['tensor_count']==220 and gate['fresh_NLL'] is None
            and len(gate['tensors'])==220 and set(gate['tensors'])==set(geometry)
            and len(item['sha256'])==64 and all(c in '0123456789abcdef' for c in item['sha256']),
            'Actual full220 terminal integrity, no inherited NLL')
    for name,expected in geometry.items():
        tensor=gate['tensors'][name]
        require(tensor['dtype']=='BF16' and tensor['finite'] is True and tensor['shape']==expected
                and len(tensor['represented_sha256'])==64,'Finite exact named BF16 terminal geometry')
    stat=Path(item['path']).stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==gate['stat'] and stat.st_size==item['bytes'],
            'Terminal identity/stat unchanged since independent full integrity pass')


def completed_trajectory(result,reference,plan):
    keys=('workload','world_size','lora_rank','lora_alpha','precision','example_order','inputs_sha256',
          'input_schedule_format','checkpoint_header_sha256','checkpoint_bytes')
    require(all(result[k]==reference[k] for k in keys) and result['trajectory'] is True
            and result['world_size']==6 and result['inputs_sha256']==plan['training_fixture']['sha256'],
            'Same original6 workload, hardware, checkpoint, schedule and LoRA objective')
    require(len(result['aggregate'])==len(reference['aggregate'])==6 and len(result['per_rank'])==6,
            'Six genuine productive updates on all six ranks')
    for i,(row,original) in enumerate(zip(result['aggregate'],reference['aggregate'])):
        require(row['repetition']==i+1 and all(row[k]==original[k] for k in ('batch_index','batch_sha256','input_tokens','target_tokens')),
                'Exact ordered original productive batches/targets')
    for rank,(actual,original) in enumerate(zip(result['per_rank'],reference['per_rank'])):
        require(actual['rank']==original['rank']==rank and actual['parameter_names']==original['parameter_names']
                and actual['initial_adapter_sha256']==original['initial_adapter_sha256'],
                'Matching actual common initial220 names/shard geometry and prewarmup digest')
        require(len(actual['rows'])==7,'One original warmup plus six productive updates')
        for repetition,(row,prior) in enumerate(zip(actual['rows'],original['rows'])):
            require(row['repetition']==repetition and row['warmup']==(repetition==0)
                    and row['optimizer_step']==(1 if repetition==0 else repetition)
                    and all(row[k]==prior[k] for k in ('batch_index','batch_sha256','input_tokens','target_tokens')),
                    'Warmup/reset and continuous genuine Adam1..6 on original local batches')


def admission(path):
    require(Path(path).resolve()==AP,'Exact root-admitted fresh terminal scorer plan')
    prep,plan=read(PREP),read(path)
    require(set(plan)==set(prep)|{'root_source_admission','root_pilot_admission'} and prep['default_off'] is True
            and prep['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True,
            'Explicit immutable source/resource and terminal admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256')),
            'Protected masks,native scorer,quality policy,resources and unresolved preparation')
    require(plan['terminal_adapters']['candidate'] is None,'Future terminal resolved only through actual root evidence')
    binding=plan['root_pilot_admission']
    require(set(binding)=={'candidate_closure','candidate_integrity'}
            and binding['candidate_closure']['path']==plan['candidate_prerequisites']['closed_readout_path']
            and binding['candidate_integrity']['path']==plan['candidate_prerequisites']['terminal_integrity_path'],
            'Exact future original6 closure and independent full terminal integrity paths')
    closure=pinned_json(binding['candidate_closure']);integrity=pinned_json(binding['candidate_integrity'])
    require(closure['schema']=='root_actual_replica_original6_runtime_closure_v1'
            and closure['status']=='CLOSED_REPLICA32_RAW_ORIGINAL6_RUNTIME_AND_TERMINALS_FINITE_ALL_QUALIFICATION_HELD'
            and closure['closure_passed'] is True and closure['actual_CUDA_fixture_eligible'] is True
            and closure['qualification'] and all(v is False for v in closure['qualification'].values())
            and all(closure['gates'][k] is True for k in plan['candidate_prerequisites']['required_closure_gates']),
            'Actual closed source/lease/initial220/six updates/finite terminal/cleanup; no inherited qualification')
    refs={k:closure[k] for k in ('AP','MF','outer_receipt','result')}
    evidence={k:pinned_json(v) for k,v in refs.items()}
    training=evidence['AP'];manifest=evidence['MF'];receipt=evidence['outer_receipt']
    require(training['job_label']==manifest['label']==receipt['label']==plan['candidate_prerequisites']['job_label']
            and training['endpoint_updates']=={'candidate':6} and training['default_off'] is False and training['dispatch_allowed'] is True
            and training['GPU_UUIDs']==plan['GPU_UUIDs'] and training['checkpoint_identity']==plan['checkpoint_identity']
            and training['worker_arguments_by_arm']==plan['candidate_prerequisites']['worker_arguments_by_arm'],
            'Exact admitted candidate-only six-update original source/cohort')
    require(manifest['source_sha256']=={**training['source_sha256'],refs['AP']['path']:refs['AP']['sha256']}
            and manifest['gpus']==receipt['gpus']==list(range(6)) and receipt['exit_code']==0 and receipt['timed_out'] is False
            and receipt['reason']=='completed' and receipt['command']==[part.replace('{output}',str(Path(refs['outer_receipt']['path']).parent/'worker'))
                                                                        for part in manifest['command']]
            and receipt['command'][receipt['command'].index('--plan')+1]==refs['AP']['path'],
            'Actual C0 outer command/source/lease-bound completed candidate cohort')
    expected_root=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/plan['candidate_prerequisites']['job_label']/'worker/candidate'
    item=integrity['terminal']
    require(refs['result']['path']==str(expected_root/'result.json') and refs['outer_receipt']['path']==str(expected_root.parents[1]/'receipt.json')
            and item['path']==str(expected_root/'adapters.full.safetensors') and item['bytes']==plan['terminal_adapters']['control']['bytes']
            and len(item['sha256'])==64 and integrity['runtime_closure']==binding['candidate_closure']
            and integrity['single_full_file_pass'] is True and integrity['logical_terminal_bytes']==item['bytes']
            and integrity['GPU_calls']==0 and integrity['training_updates']==0,
            'Fresh candidate full-file integrity linked to this actual closed original6 job')
    control=pinned_json(plan['current_default_integrity']);reference=pinned_json(plan['current_default_result'])
    require(control['status']=='CURRENT_QUALIFIED_DEFAULT6_TERMINAL_FULL_HASH220_FINITE_PASS_NO_QUALITY_SCORE'
            and control['qualified_anchor']==plan['current_qualified_anchor'],'Actual selected current-best default terminal identity')
    terminal_integrity(control,plan['terminal_adapters']['control'],plan['terminal_geometry'])
    terminal_integrity(integrity,item,plan['terminal_geometry'])
    completed_trajectory(evidence['result'],reference,plan)
    root=plan['root_source_admission']
    require(set(root)=={'path','sha256'} and sha(root['path'])==root['sha256'],'Root independent immutable source review')
    additions={str(PREP):sha(PREP),root['path']:root['sha256'],
               **{v['path']:v['sha256'] for v in [*binding.values(),*refs.values()]}}
    require(plan['source_sha256']=={**prep['source_sha256'],**additions},'Exact future admitted source/evidence closure')
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Pinned source changed: '+name)
    require(plan['endpoint_updates']=={'control':0,'candidate':0} and plan['score_order']==['control','candidate'],
            'Two saved terminal states; zero new learner or optimizer updates')
    return {**plan,'terminal_adapters':{'control':plan['terminal_adapters']['control'],'candidate':item}}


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
    primary=None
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
        primary=error
        result['status']='UNQUALIFIED_COMMON_NATIVE_SCORER_FAILURE';result['error']=type(error).__name__+': '+str(error)
        raise
    finally:
        cleanup_errors=[]
        def cleanup(stage,operation):
            try:return operation()
            except BaseException as error:
                cleanup_errors.append((stage,error))
                if primary is not None:primary.add_note(stage+': '+type(error).__name__+': '+str(error))
        parameters.clear();parameter=target=local=host=prepared=None;policy=None;selected=None
        cleanup('gc',gc.collect)
        if native is not None:cleanup('native_cache',native.clear_native_marlin_caches)
        cleanup('process_group',lambda:dist.destroy_process_group() if dist.is_initialized() else None)
        cleanup('CUBLAS_workspace',torch._C._cuda_clearCublasWorkspaces)
        cleanup('CUDA_synchronize',torch.cuda.synchronize)
        cleanup('CUDA_empty_cache',torch.cuda.empty_cache)
        result['final_allocated_bytes']=cleanup('allocator_measurement',lambda:torch.cuda.memory_allocated(rank))
        result['allocator_baseline_restored']=result['final_allocated_bytes']==initial_allocated
        cleanup('allocator_baseline',lambda:require(result['allocator_baseline_restored'],'Original exact owned allocator cleanup baseline'))
        if cleanup_errors:
            result['cleanup_errors']=[stage+': '+type(error).__name__+': '+str(error) for stage,error in cleanup_errors]
            if primary is None:result['status']='UNQUALIFIED_COMMON_NATIVE_SCORER_CLEANUP_FAILURE'
        cleanup('report_write',lambda:write(output/f'common-native-saved-quality-rank{rank}.json',result))
        if cleanup_errors:
            print(json.dumps({'primary':None if primary is None else type(primary).__name__+': '+str(primary),
                              'cleanup_errors':[stage+': '+type(error).__name__+': '+str(error) for stage,error in cleanup_errors]}),file=sys.stderr)
            if primary is None:raise cleanup_errors[0][1]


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
