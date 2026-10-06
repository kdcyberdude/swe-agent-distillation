"""ROOT-only bounded p2/group3 capacity witness; no step/export/consumption."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import launch_resum_native_K6_restore_parent_v3 as original
import native_V6_short_CPU_cache_source_compatibility_v1 as profile
import V6_nonzero_short_combined_capacity_worker_v1 as worker

c,p=original.c,original.p
PACKET=worker.CAPACITY_PACKET
WORKER=Path(worker.__file__)
CLOSURE_KIND='V6_nonzero_short_combined_capacity_pre_retirement_closure_v1'
MEMORY_SCOPE='after_torchrun_exit0_and_all_six_worker_epochs_closed_while_original_owner_live'


def link(path):return {'path':str(path),'sha256':p.sha(path)}


def source_pins():
    packet=c.checked(PACKET,p.sha(PACKET));pins=packet['source_sha256']
    c.require(packet['kind']=='V6_nonzero_short_combined_capacity_v1_CPU_candidate'
        and packet['CPU_checks_status']=='pass' and packet['CUDA_initialized'] is False
        and all(pins.get(key)==value for key,value in profile.source_pins().items()),'Exact bounded witness CPU source packet required')
    c.verify_pins(pins);return dict(pins)


def validate_manifest_without_writing(manifest):
    code="""import json,sys
from pathlib import Path
sys.path[:0]=[sys.argv[1],sys.argv[2]]
import V6_nonzero_short_combined_capacity_worker_v1 as worker
manifest=json.load(sys.stdin);expected=Path(sys.argv[3]);old=worker.controls.read_json
worker.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else old(path)
worker.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'current_p2_group3_capacity_CPU_preflight_pass','CUDA_initialized':False,'optimizer_steps':0,'production_admission':False}))
"""
    result=subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'),'-c',code,str(LAB/'adapters'),str(LAB/'orchestration'),
        str(Path(manifest['resource_request']['artifact_root'])/'manifest.json')],input=json.dumps(manifest),text=True,
        capture_output=True,timeout=360,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
    c.require(result.returncode==0,'Actual bounded capacity CPU preflight failed: '+result.stderr)
    return json.loads(result.stdout)


def build(args):
    if args.update is None:
        c.require(not args.execute,'Actual p2 and complete matching group3 are mandatory')
        return None,{'status':'CPU_held_actual_p2_group3_earned_BASE_cycle_and_source_reviews_required',
            'CUDA_initialized':False,'GPU_launch_performed':False,'optimizer_steps':0,'production_admission':False,
            'physical_gpu_indices':list(range(6)),'host_RAM_bound_GiB':192,'master_port':29806,
            'real_selected_calls':{'minimum':6,'maximum':12},'complete_group_backward':False}
    required=('rollouts','provenance','native_current_values','capacity_review','BASE_qualification','restore_review','V6_review','first_cycle')
    c.require(all(getattr(args,name) is not None for name in required),'All immutable current-state/input/review/BASE-cycle links required')
    pins=source_pins();pins[str(PACKET.relative_to(ROOT))]=p.sha(PACKET)
    prior_args=SimpleNamespace(**{**vars(args),'execute':False,'parent_packet_sha':p.sha(original.PARENT_PACKET)})
    manifest,_=original.build(prior_args)
    profile.qualification_gate(args.BASE_qualification)
    fresh_paths=[getattr(args,name).resolve(strict=True) for name in ('rollouts','provenance','native_current_values')]
    inputs=worker.benchmark.prepare(*fresh_paths,args.update.resolve(strict=True))
    if inputs['zero_variance']:
        return None,{'status':'genuine_zero_variance_group_capacity_skipped','GPU_launch_performed':False,'optimizer_steps':0,'production_admission':False}
    artifact=Path(manifest['resource_request']['artifact_root'])
    c.require(not artifact.exists(),'Fresh create-only capacity namespace required')
    registry=Path(manifest['original_update_registry']);registry_sha=p.sha(registry)
    paths=[*fresh_paths,fresh_paths[1].parent/'manifest.json']
    for path in paths:
        c.require(path.is_relative_to(LAB/'experiments'),'Matching fresh saved group must be a lab experiment')
        pins[str(path.relative_to(ROOT))]=p.sha(path)
    for spec in (args.capacity_review,args.BASE_qualification):
        path=Path(spec['path']);c.require(p.sha(path)==spec['sha256'],'Exact immutable witness proof/review SHA required')
        pins[str(path.relative_to(ROOT))]=spec['sha256']
    bounds=worker.benchmark.storage.workload_bounds(inputs);metadata=inputs['checkpoint_metadata']
    manifest.update(kind=worker.KIND,production_admission=False,input_consumption=False,candidate_checkpoint_consumption=False,
        checkpoint_loads=1,comparison_branches=list(worker.benchmark.BRANCHES),comparison_tolerance=None,
        selected_call_keys=[list(key) for key in sorted(inputs['cache_selected_keys'])],actual_workload_bounds=bounds,
        benchmark_prepared_rollouts=str(fresh_paths[0]),benchmark_provenance=str(fresh_paths[1]),benchmark_native_current_values=str(fresh_paths[2]),
        capacity_CPU_packet=link(PACKET),capacity_source_review=args.capacity_review,actual_earned_BASE_combined_qualification=args.BASE_qualification,
        current_export_training_state=link(args.update.resolve(strict=True)/'training_state.json'),
        qualified_current_policy={'version':metadata['policy_version'],'checkpoint':metadata['adapter_sha256']},
        native_storage_profile=profile.PROFILE,whole_CPU_cache_enabled=True,short_local_head8_enabled=True,
        COMMON_deterministic_algorithms=True,COMMON_warn_only=False,CUBLAS_WORKSPACE_CONFIG=':4096:8',
        maximum_combined_tokens=bounds['maximum_combined_tokens'],maximum_action_tokens=bounds['maximum_action_tokens'],
        original_registry_lookup={'path':str(registry),'sha256':registry_sha},
        original_registry_exact_byte_snapshot={'path':str(artifact/'original_V6_registry_snapshot.json'),'sha256':registry_sha},
        source_sha256=dict(sorted({**manifest['source_sha256'],**pins}.items())))
    command=manifest['command'];command[command.index(str(original.WORKER))]=str(WORKER)
    command[command.index('--master-port=29803')]='--master-port=29806'
    command.insert(command.index(str(ROOT/'benchmarks/.venv/bin/torchrun')),'CUBLAS_WORKSPACE_CONFIG=:4096:8')
    start=command.index(str(ROOT/'benchmarks/.venv/bin/torchrun'))
    manifest['capacity_worker_command']=command[start:]
    manifest['coordinator_command']=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(__file__).resolve()),
        '--coordinator','--manifest',str(artifact/'manifest.json')]
    manifest['command']=command[:start]+manifest['coordinator_command']
    manifest['resource_request'].update(ports=[29806],timeout_seconds=1800,disk_output_quota_gib=3)
    return manifest,validate_manifest_without_writing(manifest)


def execute(manifest,ready):
    worker.source_gate(manifest)
    artifact=Path(manifest['resource_request']['artifact_root']);resources=c.live_preflight(manifest,artifact)
    lookup=manifest['original_registry_lookup'];data=Path(lookup['path']).read_bytes()
    c.require(hashlib.sha256(data).hexdigest()==lookup['sha256'],'Original approved registry changed before capacity launch')
    artifact.mkdir(mode=0o700)
    snapshot=Path(manifest['original_registry_exact_byte_snapshot']['path'])
    with snapshot.open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
    c.require(p.sha(snapshot)==lookup['sha256']==manifest['original_registry_exact_byte_snapshot']['sha256'],'Exact byte registry snapshot required')
    p.create(artifact/'manifest.json',manifest)
    p.create(artifact/'parent_actual_capacity_CPU_preflight_v1.json',ready)
    p.create(artifact/'parent_admission_v1.json',{'root_authorized_once':True,'manifest_sha256':p.sha(artifact/'manifest.json'),
        'optimizer_steps':0,'optimizer_admission':False,'production_admission':False,'no_swap':True,**resources})
    owner=c.launch_owned(manifest,artifact,lambda owner:None,allowed=[manifest['coordinator_command']])
    return {'launched_once':True,'original_owner':owner,'optimizer_steps':0,'production_admission':False,'input_consumption':False}


def coordinator(path):
    path=Path(path).resolve(strict=True);artifact=path.parent;manifest=c.load(path)
    worker.preflight(path)
    deadline=time.monotonic()+30
    while not (artifact/'parent_owned_v1.json').exists() and time.monotonic()<deadline:time.sleep(.1)
    owner=c.load(artifact/'parent_owned_v1.json');admission=c.load(artifact/'parent_admission_v1.json')
    c.require(owner['main_pid']==os.getpid() and owner['invocation_id']==os.environ.get('INVOCATION_ID')
        and owner['control_group']==Path('/proc/self/cgroup').read_text().strip().partition('0::')[2]
        and admission['root_authorized_once'] is True and admission['manifest_sha256']==p.sha(path),
        'Exact live capacity coordinator owner/admission required')
    c.p.identity(c.p.Ops(),manifest['unit'],[manifest['coordinator_command']],invocation=owner['invocation_id'])
    try:
        result=subprocess.run(manifest['capacity_worker_command'],cwd=ROOT,env=os.environ.copy(),
            timeout=manifest['resource_request']['timeout_seconds']-60)
        c.require(result.returncode==0,'Capacity torchrun failed; actual failure preserved without retry')
        links={};epochs=set()
        for rank in range(6):
            file=artifact/f'rank_{rank}_result.json';raw=c.load(file)
            proc=Path('/proc')/str(raw['worker_pid'])/'stat'
            c.require(raw['rank']==rank and raw['status']=='actual_nonzero_policy_combined_capacity_forward_backward_complete'
                and raw['manifest_sha256']==p.sha(path) and raw['invocation_id']==owner['invocation_id']
                and raw['source_sha256']==manifest['source_sha256'] and not (artifact/f'rank_{rank}_failure.json').exists()
                and (not proc.exists() or int(proc.read_text().rsplit(')',1)[1].split()[19])!=raw['worker_start_ticks']),
                'All six successful capacity worker epochs must close before memory capture')
            epochs.add((raw['worker_pid'],raw['worker_start_ticks']));links[str(rank)]=link(file)
        c.require(len(epochs)==6,'Six distinct closed capacity worker epochs required')
        c.p.identity(c.p.Ops(),manifest['unit'],[manifest['coordinator_command']],invocation=owner['invocation_id'])
        directory=Path('/sys/fs/cgroup')/owner['control_group'].lstrip('/')
        memory={'peak_bytes':int((directory/'memory.peak').read_text()),
            'current_bytes':int((directory/'memory.current').read_text()),
            'max_bytes':int((directory/'memory.max').read_text()),'cgroup':str(directory)}
        c.require(0<memory['peak_bytes']<=160*2**30 and memory['max_bytes']==192*2**30,
            'Actual owner-live post-child wholeunit capacity peak must fit160GiB')
        p.create(artifact/'capacity_pre_retirement_closure_v1.json',{'kind':CLOSURE_KIND,'status':'pass',
            'current_boot_id':profile.current_boot(),'manifest':link(path),'parent_owned':link(artifact/'parent_owned_v1.json'),
            'source_sha256':manifest['source_sha256'],'invocation_id':owner['invocation_id'],
            'torchrun_exit_code':result.returncode,'all_six_worker_epochs_closed':True,'rank_results':links,
            'actual_memory':memory,'memory_peak_scope':MEMORY_SCOPE,'production_admission':False,'optimizer_steps':0})
    except BaseException:
        p.create(artifact/'capacity_coordinator_failure_v1.json',{'status':'failure','error':traceback.format_exc(limit=40),
            'production_admission':False,'optimizer_steps':0})
        raise


def verify_actual_capacity(path,terminal):
    """Read a closed successful witness; ROOT separately admits its observed envelope."""
    path=Path(path).resolve(strict=True);manifest=c.load(path);worker.source_gate(manifest)
    artifact=path.parent;owner=c.load(artifact/'parent_owned_v1.json')
    c.require(manifest['kind']==worker.KIND and manifest['unit']==owner['unit'],'Exact saved capacity owner namespace required')
    closed=profile.checked(terminal)
    c.require(closed['kind']=='ROOT_V6_nonzero_short_combined_capacity_terminal_v1'
        and closed['status']=='pass' and closed['current_boot_id']==profile.current_boot()
        and closed['manifest_sha256']==p.sha(path) and closed['unit']==owner['unit']
        and closed['invocation_id']==owner['invocation_id'] and closed['main_pid']==owner['main_pid']
        and closed['main_start_ticks']==owner['main_start_ticks'] and closed['natural_terminal'] is True
        and closed['all_child_return_codes_zero'] is True and closed['exact_original_lease_closed'] is True
        and 0<closed['actual_unit_memory_peak_bytes']<=160*2**30 and closed['actual_cgroup_memory_max_bytes']==192*2**30,
        'Actual successful owned unit terminal/final cumulative160GiB/lease closure required')
    closure_spec=closed['pre_retirement_closure'];closure=profile.checked(closure_spec)
    c.require(Path(closure_spec['path'])==artifact/'capacity_pre_retirement_closure_v1.json'
        and closure['kind']==CLOSURE_KIND and closure['status']=='pass'
        and closure['current_boot_id']==profile.current_boot() and closure['manifest']==link(path)
        and closure['parent_owned']==link(artifact/'parent_owned_v1.json')
        and closure['source_sha256']==manifest['source_sha256'] and closure['invocation_id']==owner['invocation_id']
        and closure['torchrun_exit_code']==0 and closure['all_six_worker_epochs_closed'] is True
        and closure['memory_peak_scope']==MEMORY_SCOPE and set(closure['rank_results'])==set(map(str,range(6)))
        and closure['actual_memory']['peak_bytes']==closed['actual_unit_memory_peak_bytes']
        and closure['actual_memory']['max_bytes']==closed['actual_cgroup_memory_max_bytes']
        and closure['actual_memory']['cgroup']==str(Path('/sys/fs/cgroup')/owner['control_group'].lstrip('/')),
        'Actual owner-live post-child peak closure must be saved before transient unit retires')
    snapshot=manifest['original_registry_exact_byte_snapshot'];profile.checked(snapshot)
    c.require(snapshot['sha256']==manifest['original_registry_lookup']['sha256'],'Saved byte snapshot differs from approved lookup hash')
    mutable=str(Path(manifest['original_update_registry']).relative_to(ROOT))
    proofs={key:value for key,value in manifest['source_sha256'].items() if key!=mutable};c.verify_pins(proofs)
    proofs[str(Path(terminal['path']).relative_to(ROOT))]=terminal['sha256']
    proofs[str(Path(closure_spec['path']).relative_to(ROOT))]=closure_spec['sha256']
    for file in artifact.rglob('*'):
        if file.is_file() and file.name not in ('unit.log','resource_monitor.jsonl'):
            proofs[str(file.relative_to(ROOT))]=p.sha(file)
    metadata=profile.checked(manifest['current_export_training_state'])
    inventory=c.load(LAB/'inventory/hardware.json')['gpus'];rows={};epochs=set()
    for rank in range(6):
        raw=c.load(artifact/f'rank_{rank}_result.json')
        c.require(closure['rank_results'][str(rank)]==link(artifact/f'rank_{rank}_result.json'),'Post-child closure must pin all actual raw rows')
        c.require(raw['status']=='actual_nonzero_policy_combined_capacity_forward_backward_complete'
            and raw['rank']==raw['physical_index']==rank and raw['gpu_uuid']==inventory[rank]['uuid']
            and raw['current_boot_id']==profile.current_boot() and raw['manifest_sha256']==p.sha(path)
            and raw['invocation_id']==owner['invocation_id'] and raw['worker_cgroup']=='0::'+owner['control_group']
            and raw['source_sha256']==manifest['source_sha256'] and raw['qualified_current_policy']==manifest['qualified_current_policy']
            and raw['initial_adapter_sha256']==manifest['qualified_current_policy']['checkpoint']
            and raw['initial_optimizer_rng_state_sha256']==metadata['rank_state_sha256'][str(rank)]
            and raw['COMMON_deterministic_algorithms'] is True and raw['COMMON_warn_only'] is False
            and raw['CUBLAS_WORKSPACE_CONFIG']==':4096:8' and raw['native_storage_profile']==profile.PROFILE
            and raw['maximum_combined_tokens']==manifest['maximum_combined_tokens']
            and raw['maximum_action_tokens']==manifest['maximum_action_tokens']
            and raw['optimizer_steps']==0 and raw['input_consumption'] is False and raw['production_admission'] is False
            and raw['CPU_CUDA_RNG_exact'] is True and raw['AdamW_state_unchanged'] is True
            and raw['all60_actual_selected_nonzero_adapter_bytes_verified'] is True
            and raw['actual_resident_adapter_sha256']==manifest['qualified_current_policy']['checkpoint']
            and raw['actual_forward_backward_pass'] is True and raw['all_adapter_gradients_finite'] is True
            and raw['CPU_cache_limit_bytes']==profile.FULL_CPU_BYTES and raw['frozen_base_parameters_with_grad']==0
            and raw['gradient_comparison']['all_six_ranks_exact_equal'] is True and raw['cache_released_after_backward'] is True
            and raw['actual_unit_memory_peak_bytes']<=closed['actual_unit_memory_peak_bytes'] and raw['actual_cgroup_memory_max_bytes']==192*2**30,
            'All6 actual successful same-source/currentstate/UUID/owner/bitwise/160GiB capacity rows required')
        epochs.add((raw['worker_pid'],raw['worker_start_ticks']));rows[str(rank)]=raw
    c.require(len(epochs)==6,'Six distinct actual capacity worker epochs required')
    return {'manifest':manifest,'owner':owner,'all6_raw_rank_results':rows,'source_and_raw_proofs':dict(sorted(proofs.items())),
        'actual_terminal':closed,'actual_pre_retirement_closure':closure,
        'actual_maximum_combined_tokens':manifest['maximum_combined_tokens'],'actual_maximum_action_tokens':manifest['maximum_action_tokens'],
        'production_admission':False,'original8767_2032_profile_silently_widened':False,
        'minimum_future_envelope_successor':'Explicitly bind observed CURRENT capacity bounds; retain BASE full144 exact math proof and original fallback outside the newly earned geometry.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--coordinator',action='store_true');parser.add_argument('--manifest',type=Path)
    parser.add_argument('--id',default='RESUMNATIVEK6RESTOREV6CAPACITYP2G3')
    for name in ('update','rollouts','provenance','native-current-values'):parser.add_argument('--'+name,type=Path)
    for name in ('capacity-review','BASE-qualification','restore-review','V6-review','first-cycle'):
        parser.add_argument('--'+name,type=Path);parser.add_argument('--'+name+'-sha')
    args=parser.parse_args()
    if args.coordinator:
        c.require(args.manifest is not None and not args.execute,'Only exact owned coordinator entry required')
        coordinator(args.manifest);return
    for name in ('capacity_review','BASE_qualification','restore_review','V6_review','first_cycle'):
        path,digest=getattr(args,name),getattr(args,name+'_sha')
        c.require((path is None)==(digest is None),'Exact proof path/SHA pair required')
        setattr(args,name,None if path is None else {'path':str(path.resolve()),'sha256':digest})
    manifest,ready=build(args)
    print(json.dumps(execute(manifest,ready) if args.execute else {'manifest':manifest,**ready}),flush=True)


if __name__=='__main__':main()
