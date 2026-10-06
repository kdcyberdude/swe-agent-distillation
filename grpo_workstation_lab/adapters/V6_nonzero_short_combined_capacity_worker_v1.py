"""Original current V6 loader/owner guards and two isolated COMMON capacity arms."""
import ast
import copy
from types import FunctionType

import exact_prefix_factory25_same_state_worker_v1 as _capacity_worker_source
for name,value in _capacity_worker_source.__dict__.items():
    if not name.startswith('__'):globals()[name]=value
for name,value in _capacity_worker_source.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is _capacity_worker_source.__dict__:
        bound=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound
import resum_native_K6_restore_only_v2 as original_restore
import resum_grpo_training_native_value_v6 as learner
import native_V6_short_CPU_cache_source_compatibility_v1 as profile
import V6_nonzero_short_combined_capacity_comparison_v1 as benchmark

KIND='V6_nonzero_short_combined_capacity_parent_v1'
CAPACITY_PACKET=LAB/'reports/V6_nonzero_short_combined_capacity_v1_CPU_candidate.json'
CAPACITY_REVIEW_KIND='V6_nonzero_short_combined_capacity_v1_independent_source_review'
SOURCE_RECORD=learner.SOURCE_RECORD
RESTORE_PACKET=original_restore.RESTORE_PACKET
checkpoint_identity,initial_native_audit,restore_source_gate=original_restore.checkpoint_identity,original_restore.initial_native_audit,original_restore.restore_source_gate


def source_gate(manifest):
    packet=profile.checked(manifest['capacity_CPU_packet']);review=profile.checked(manifest['capacity_source_review'])
    require(manifest['capacity_CPU_packet']=={'path':str(CAPACITY_PACKET),'sha256':profile.sha(CAPACITY_PACKET)}
        and packet['kind']=='V6_nonzero_short_combined_capacity_v1_CPU_candidate'
        and packet['CPU_checks_status']=='pass' and packet['CUDA_initialized'] is False
        and review['kind']==CAPACITY_REVIEW_KIND and review['status']=='pass' and review['independent_review'] is True
        and review['reviewed_packet']==manifest['capacity_CPU_packet'] and review['source_sha256']==packet['source_sha256']
        and all(manifest['source_sha256'].get(key)==value for key,value in packet['source_sha256'].items()),
        'Exact independent bounded capacity source review required')
    profile.qualification_gate(manifest['actual_earned_BASE_combined_qualification'])
    require(profile.checked(manifest['actual_earned_BASE_combined_qualification'])['qualified_current_policy']==
        {'version':'base','checkpoint':profile.BASE_POLICY_CHECKPOINT},'Reuse earned BASE equality with its original state scope')


_current_preflight_tree=copy.deepcopy(original_restore._preflight_tree)
_current_preflight_tree.body[0].name='_current_state_preflight'
_preflight_changes=0
for node in ast.walk(_current_preflight_tree):
    if isinstance(node,ast.Constant) and node.value=='resum_native_K6_restore_parent_v3':node.value=KIND;_preflight_changes+=1
require(_preflight_changes==1,'Exact unchanged current-state restore gate required')
exec(compile(ast.fix_missing_locations(_current_preflight_tree),__file__,'exec'),globals())


def preflight(path):
    import torch
    require(not torch.cuda.is_initialized(),'Capacity CPU/source admission must precede CUDA')
    manifest=controls.read_json(path);source_gate(manifest)
    manifest,metadata,_=_current_state_preflight(path)
    require(manifest['optimizer_steps']==0 and manifest['optimizer_admission'] is False
        and manifest['production_admission'] is False and manifest['input_consumption'] is False
        and manifest['candidate_checkpoint_consumption'] is False and manifest['checkpoint_loads']==1
        and manifest['comparison_branches']==list(benchmark.BRANCHES) and manifest['comparison_tolerance'] is None,
        'Exact isolated zero-step capacity scope required')
    request=manifest['resource_request']
    require(request['host_ram_peak_gib_estimate']==160 and request['host_ram_reserve_gib']==32
        and request['ports']==[29806] and request['timeout_seconds']==1800,'Exact bounded capacity resources required')
    coordinator=[str(ROOT/'benchmarks/.venv/bin/python'),str(LAB/'orchestration/launch_V6_nonzero_short_combined_capacity_parent_v1.py'),
        '--coordinator','--manifest',str(Path(path).resolve())]
    child=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--nproc-per-node=6','--max-restarts=0',
        '--master-addr=127.0.0.1','--master-port=29806',str(Path(__file__).resolve()),'--manifest',str(Path(path).resolve())]
    prefix=['/usr/bin/env','--chdir='+str(ROOT),'CUDA_DEVICE_ORDER=PCI_BUS_ID','CUDA_VISIBLE_DEVICES=0,1,2,3,4,5',
        'QAT_LAB_GPU_LEASE=1','PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True','OMP_NUM_THREADS=4','MKL_NUM_THREADS=4',
        'CUBLAS_WORKSPACE_CONFIG=:4096:8']
    require(manifest['coordinator_command']==coordinator and manifest['capacity_worker_command']==child
        and manifest['command']==prefix+coordinator,'Exact original six-rank child under owned memory-closure coordinator required')
    inputs=benchmark.prepare(*(controls.pinned(manifest[name],manifest['source_sha256']) for name in
        ('benchmark_prepared_rollouts','benchmark_provenance','benchmark_native_current_values')),Path(manifest['update_dir']))
    require(not inputs['zero_variance'],'Zero-variance original group skips capacity work without qualification')
    require(manifest['selected_call_keys']==[list(key) for key in sorted(inputs['cache_selected_keys'])]
        and manifest['actual_workload_bounds']==benchmark.storage.workload_bounds(inputs),
        'Prespecified original geometry selection and actual input bounds changed')
    inputs.update(cache_resource_bounds={'peak_budget_bytes':160*2**30,'host_reserve_bytes':32*2**30},
        cache_owner_expectation={'unit':manifest['unit'],'artifact_root':request['artifact_root']})
    require(not torch.cuda.is_initialized(),'Capacity CPU gate initialized CUDA')
    return manifest,metadata,inputs


_owned_tree=copy.deepcopy(_capacity_worker_source._owned);_owner_changes=0
for node in ast.walk(_owned_tree):
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name=='resum_grpo_training_native_value_v4':alias.name='resum_grpo_training_native_value_v6';_owner_changes+=1
require(_owner_changes==1,'Original six-rank owner header import required')
exec(compile(ast.fix_missing_locations(_owned_tree),__file__,'exec'),globals())
_load_tree=copy.deepcopy(_capacity_worker_source._load);_load_tree.name='load_current_checkpoint';_load_changes=0
for node in ast.walk(_load_tree):
    if isinstance(node,ast.Compare) and ast.unparse(node)=="set(actual_state['optimizer_step_values']) == {1.0}":
        node.comparators[0]=ast.parse("{float(metadata['updates_completed'])}",mode='eval').body;_load_changes+=1
require(_load_changes==1,'Only persisted actual optimizer count changes original state loader')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_load_tree],type_ignores=[])),__file__,'exec'),globals())


def actual_adapter_proof(policy,metadata):
    import torch
    from check_nonzero_lora import expected_shapes
    shapes=expected_shapes(controls.read_json(learner.BASE/'config.json')['text_config'],32)
    state=learner.old.resum.adapter_state(policy)
    require(len(policy.text_model.layers)==60 and set(state)==set(shapes)
        and all(tuple(state[name].shape)==shape and state[name].dtype==torch.bfloat16
            and torch.isfinite(state[name]).all() for name,shape in shapes.items()),'Every exact current selected adapter tensor shape/dtype/finite required')
    checksum=learner.adapter_checksum(state)
    nonzero={name:int(torch.count_nonzero(tensor)) for name,tensor in state.items() if name.endswith('lora_B.weight')}
    layers={int(name.split('.layers.',1)[1].split('.',1)[0]) for name in nonzero}
    require(checksum==metadata['adapter_sha256'] and layers==set(range(60)) and all(value>0 for value in nonzero.values()),
        'Actual selected nonzero B bytes in every required projection across all60 layers must match current export')
    return {'all60_actual_selected_nonzero_adapter_bytes_verified':True,'actual_resident_adapter_sha256':checksum,
        'exact_selected_B_nonzero_elements':nonzero,'selected_adapter_tensor_count':len(state)}


def run(path):
    import torch
    import torch.distributed as dist
    from learner_suffix_discriminator_v2 import atomic_new_json
    require(not torch.cuda.is_initialized() and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8',
        'Strict COMMON workspace must precede CUDA')
    torch.use_deterministic_algorithms(True,warn_only=False)
    manifest,metadata,inputs,output,rank,identity=owned_start(path)
    evidence={'rank':rank,**identity,'worker_pid':os.getpid(),
        'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'current_boot_id':profile.current_boot(),'invocation_id':os.environ['INVOCATION_ID'],
        'worker_cgroup':Path('/proc/self/cgroup').read_text().strip(),'manifest_sha256':controls.digest(path),
        'source_sha256':manifest['source_sha256'],'optimizer_steps':0,'optimizer_admission':False,'production_admission':False,
        'input_consumption':False,'candidate_checkpoint_consumption':False,'checkpoint_loads':1,
        'qualified_current_policy':{'version':metadata['policy_version'],'checkpoint':metadata['adapter_sha256']},
        'initial_adapter_sha256':metadata['adapter_sha256'],'initial_optimizer_rng_state_sha256':metadata['rank_state_sha256'][str(rank)],
        'COMMON_deterministic_algorithms':True,'COMMON_warn_only':False,'CUBLAS_WORKSPACE_CONFIG':':4096:8',
        'native_storage_profile':profile.PROFILE,**manifest['actual_workload_bounds']}
    atomic_new_json(output/f'rank_{rank}_started.json',evidence)
    try:
        before_files=immutable_inputs(manifest)
        with benchmark.factory25_scope():
            policy,optimizer,device,before_state=load_current_checkpoint(manifest,metadata,rank)
            adapter_proof=actual_adapter_proof(policy,metadata)
            def forbidden_step(*args,**kwargs):raise RuntimeError('Capacity optimizer steps are forbidden')
            optimizer.step=forbidden_step
            cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state(device).clone();branches={}
            for branch in benchmark.BRANCHES:
                directory=output/branch
                if rank==0:directory.mkdir(mode=0o700)
                dist.barrier();reset_branch(policy,optimizer,device,cpu_rng,cuda_rng)
                result=benchmark.run_branch(policy,optimizer,inputs,device,directory/'original_native_audit',manifest['source_sha256'],branch)
                require(state_summary(optimizer.state_dict())==before_state and torch.equal(torch.get_rng_state(),cpu_rng)
                    and torch.equal(torch.cuda.get_rng_state(device),cuda_rng),'Capacity arm changed actual AdamW/CPU-CUDA RNG')
                gradients=save_gradients(policy,optimizer,directory,rank,result)
                branches[branch]={**result,'diagnostic_gradients':gradients}
                atomic_new_json(directory/f'rank_{rank}_result.json',{**evidence,**branches[branch]})
            comparison=compare_gradients(branches['baseline']['diagnostic_gradients'],
                branches['whole_cpu_cache_short_local_head8']['diagnostic_gradients'],device)
            require(comparison['all_six_ranks_exact_equal'] is True and comparison['global_unequal_elements']==0
                and comparison['global_max_abs_difference']==comparison['global_relative_l2_difference']==0,
                'Current-state selected named gradients must be byte exact with no tolerance')
            optimizer.zero_grad(set_to_none=True)
            require(all(parameter.grad is None for parameter in policy.parameters() if parameter.requires_grad),'Capacity gradients must close')
        require(immutable_inputs(manifest)==before_files,'Capacity source inputs or exported state changed')
        memory=benchmark.storage.actual_memory_gate(inputs)
        require(memory['same_unit_baseline_memory_peak_bytes']<=160*2**30 and memory['cgroup_memory_max_bytes']==192*2**30,
            'Actual cumulative combined capacity must fit160GiB in original192GiB unit')
        candidate=branches['whole_cpu_cache_short_local_head8'];before_cache=candidate['cache_memory_admission']
        released=not benchmark.storage._ACTIVE_SCOPE and not benchmark.storage.native._CPU_CACHE and benchmark.storage.native.CPU_LIMIT_BYTES==profile.ORIGINAL_CPU_BYTES
        require(released,'Original packed cache bindings and bytes must close before publication')
        atomic_new_json(output/f'rank_{rank}_result.json',{**evidence,
            'status':'actual_nonzero_policy_combined_capacity_forward_backward_complete','branches':branches,
            'gradient_comparison':comparison,'whole_CPU_cache_enabled':True,'short_local_head8_enabled':True,
            'CPU_cache_limit_bytes':profile.FULL_CPU_BYTES,'actual_forward_backward_pass':True,
            **adapter_proof,
            'cache_released_after_backward':released,
            'all_adapter_gradients_finite':True,'frozen_base_parameters_with_grad':sum(parameter.grad is not None for parameter in policy.parameters() if not parameter.requires_grad),
            'actual_pre_cache_unit_memory_peak_bytes':before_cache['same_unit_baseline_memory_peak_bytes'],
            'actual_unit_memory_peak_bytes':memory['same_unit_baseline_memory_peak_bytes'],
            'actual_cgroup_memory_max_bytes':memory['cgroup_memory_max_bytes'],'actual_memory':memory,
            'CPU_CUDA_RNG_exact':True,'AdamW_state_unchanged':True,'published_checkpoint_files_unchanged':True,
            'checked_input_file_sha256':before_files,'complete_group_backward':False,'full_K6_speed_qualification':False,
            'end_to_end_half_elapsed_verified':False})
    except Exception:
        atomic_new_json(output/f'rank_{rank}_failure.json',{**evidence,'error':traceback.format_exc(limit=40)});raise
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True)
    run(parser.parse_args().manifest)
