"""Default-off continuous learner metadata closure; no tensor/trace/source-registry reads."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import pathlib
import resource
import signal
import sys
import time

H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='sft31-current-ten-minute-sustained-resume-20261010-'
COST={'CPU':46,'math_threads':1,'RAM_bytes':4*2**30,'wall_seconds':90,
      'metadata_source_bytes':128*2**20,'tensor_payload_bytes':0,'report_bytes':2*2**20}
QUAL=dict.fromkeys(('numerical','pilot','performance','broader_quality','sustained_MFU','time_to_equivalent_quality','hardware_limit'),False)
LOCAL,LAYER,CAP=2745630720,300367872,3045998592
LEASE=H/'sft31-current-raw-resident-original6-training-readout-resume-20261009-reader-v1.py'
STATE=H/'sft31-current-GPU-accum-original6-resume-20261010-runtime-reader-v1.py'
COUNTS=H/(P+'candidate-v1.py')

def require(ok,message):
    if not ok:raise ValueError(message)

def unique(pairs):
    result={}
    for k,v in pairs:
        require(k not in result,'Duplicate metadata key');result[k]=v
    return result

class Metadata:
    def __init__(self):self.values={};self.pins={};self.bytes=0
    def read(self,path,expected=None):
        path=Path(path).resolve();key=str(path)
        require(path.is_relative_to(ROOT) and path.suffix in ('.json','.py'),'Named source/JSON only; no tensors/traces')
        if key not in self.values:
            before=path.stat();cap=96*2**20 if path.name=='result.json' else 4*2**20
            require(before.st_size<=cap,'Bounded metadata file')
            self.bytes+=before.st_size;require(self.bytes<=COST['metadata_source_bytes'],'Whole metadata/source budget')
            data=path.read_bytes();after=path.stat()
            require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'Stable metadata identity')
            self.pins[key]={'path':key,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
            self.values[key]=json.loads(data,object_pairs_hook=unique) if path.suffix=='.json' else data.decode()
        if expected is not None:require(self.pins[key]['sha256']==expected['sha256'] and self.pins[key]['bytes']==expected['bytes'],'Exact evidence bytes/SHA')
        return self.values[key]
    def pinned(self,ref):return self.read(ref['path'],ref)

def retained(meta,ref,name,namespace):
    source=meta.pinned(ref);node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),ref['path']+':unchanged_'+name,'exec'),namespace)
    return namespace[name]

def counts(N):
    require(type(N) is int and 1<=N<=512,'Actual productiveN bounds')
    return {'outer':120*(N+1),'VJP':700*(N+1),'gathers':119+118*N,'phases':2*(N+1),
            'strict':{'warmup':120,'productive':120*N},'backwards':60*(N+1),'restores':120*(N+1)}

def layer(raw,N):
    expected=counts(N);s=raw['stats'];p=s['layer_protocol']
    phases=[[rep,phase] for rep in range(N+1) for phase in ('forward','backward')]
    require(raw['completed'] is True and raw['actual_training_updates']==N and not raw['primary_failure_retained']
      and raw['no_numerical_training_quality_or_performance_promotion'] and p['completed']
      and p['phases']==phases and p['layer_forward_recompute_calls']==s['owner_layer_visits']==expected['outer']
      and p['private_VJP_calls']==expected['VJP'] and s['raw_gathers_started']==s['raw_gathers_returned']==expected['gathers']
      and p['prepared_alias_subclass_guard_bound_at_install'] and p['methods_and_private_class_restored']
      and not p['cleanup_errors'] and p['module_full_backward_hooks']==0 and p['performance_ready'] is False,
      'ActualN phases/entries/VJP/raw-gather/aliases/owned restoration')
    require(p['new_device_synchronizations_started']==p['new_device_synchronizations_returned']==2*expected['gathers']
      and p['FSDP_Work_waits_started']==p['FSDP_Work_waits_returned']>=0
      and s['cleanup_device_sync_started']==s['cleanup_device_sync_returned']==1
      and s['owner_eviction_stream_sync_calls']==expected['gathers']-1 and s['owner_close_stream_sync_calls']==1
      and not s['sharded_cleanup_errors'] and s['raw_group_cleanup'] in ('explicit_owned_group_on_partial_route','unchanged_original_endpoint_destroyed_all_groups'),
      'Actual work/device/stream and separatePG cleanup counts')
    require(s['local_shard_bytes']==LOCAL and s['maximum_layer_buffer_bytes']==LAYER and s['raw_cap_bytes']==CAP
      and s['original_global_raw_bytes']==16473784320 and LOCAL<s['final_raw_bytes_before_close']<=s['raw_peak_bytes']<=CAP
      and s['native_removed']==410 and s['raw_misses']==0 and s['FSDP_native_weights']==0
      and s['trainable_parameter_objects']==220 and s['head_alias'] and s['full_raw_preload_completed']
      and s['owned_raw_released'] and s['methods_restored'],'410 raw/220/trainable and one-buffer storage contract')
    return {'layer_entries':expected['outer'],'private_VJPs':expected['VJP'],'raw_gathers':expected['gathers'],
            'new_device_syncs':p['new_device_synchronizations_returned'],'pending_FSDP_Work_waits':p['FSDP_Work_waits_returned'],
            'raw_peak_bytes':s['raw_peak_bytes'],'hidden_stream_chronology':None}

def mlp(receipt,rank,N):
    s=receipt['stats'];e=counts(N)
    require(receipt['rank']==rank and receipt['mode']=='candidate' and receipt['completed'] and not receipt['primary_failure_retained']
      and receipt['all_qualification_held'] and s['installed_MLPs']==60 and s['MLP_instance_forwards_restored']
      and s['outer_checkpoints_preserved'] and s['original_MLP_arithmetic_preserved'] and s['installed_before_original_warmup']
      and s['candidate_module_source_sha256']=='02b08e154295bd2d93be83394f0f25c864d63e80621833d2e2d968c493193b6b'
      and s['candidate_forward_source_sha256']=='a7e6f4181d9c93cbf53c764df3b2edbde0b5627cf305d56db9fc304d3d3a79d9'
      and s['expected_private_VJP_calls_per_backward']==700 and s['expected_total_private_VJP_calls']==e['VJP']
      and s['expected_outer_layer_entries']==e['outer'] and s['forward_replay_calls_removed'] is None,
      'All60 actual MLP methods restored, same arithmetic/outer checkpoints, dynamic count declarations')

def trajectory(actual,plan,N):
    rows=actual['rows'];require(len(rows)==N+1,'One discarded warmup plus genuineN rows')
    for rep,row in enumerate(rows):
        batch=plan['original_corpus']['batches'][0 if rep==0 else (rep-1)%6]
        require(row['repetition']==rep and row['optimizer_step']==max(1,rep) and row['warmup'] is (rep==0)
          and row['profiled'] is False and row['batch_index']==batch['index'] and row['batch_sha256']==batch['sha256']
          and row['global_input_tokens']==batch['global_input_tokens'] and row['global_target_tokens']==batch['global_target_tokens']
          and math.isfinite(row['global_loss_contribution']) and math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm']>0
          and len(json.dumps(row,allow_nan=False).encode())<=32768,'Actual original examples/masks/global normalization and continuous Adam rows')
        require(row['nonzero_lora_a_gradient_count']==0 if rep<=1 else row['nonzero_lora_a_gradient_count']>0,'First zero then later nonzero LoRA-A gradient evidence')
        if rep:
            require(type(row['root_complete_nanoseconds']) is int and row['root_complete_nanoseconds']>0
               and row['root_complete_seconds']==row['root_complete_nanoseconds']/1e9,'Actual int64 root completion clock')
    return rows

def close(review,meta):
    plan=meta.pinned(review['GPU_AP']);manifest=meta.pinned(review['GPU_MF']);mode=plan['sustained_runtime']['mode']
    require(mode in ('integration','sustained'),'Exact prepared cohort')
    prep=meta.read(H/(P+f'preparation-{mode}-v3.json'))
    require(plan['default_off'] is False and plan['dispatch_allowed'] is True and plan['endpoint_updates']=={'candidate':512}
       and all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256','hold_reason','layer_sharded_binding','inner_mlp_replay')),
       'Actual protected continuous AP')
    require(manifest['source_sha256']=={**plan['source_sha256'],review['GPU_AP']['path']:review['GPU_AP']['sha256']},'Exact MF=APsources+APpin')
    archive=meta.pinned(review['postrun_source_archive_closure']);admission=meta.pinned(review['GPU_source_admission'])
    registry=hashlib.sha256(json.dumps(manifest['source_sha256'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    require(archive['schema']=='root_actual_training_source_archive_closure_v1' and archive['passed']
      and archive['current_and_archived_sources_closed'] and archive['source_registry_sha256']==registry
      and archive['AP']==review['GPU_AP'] and archive['MF']==review['GPU_MF'] and archive['source_count']==len(manifest['source_sha256'])
      and archive['executed_training_source_sha256']==plan['source_check']['executed_training_source_sha256']
      and admission['passed'] and admission['AP']==review['GPU_AP'] and admission['MF']==review['GPU_MF'],
      'Reuse actual separate predispatch and postrun source/archive closures; no source-registry pass')
    meta.pinned(archive['actual_receipt'])
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/plan['job_label'];active=job/'worker/candidate'
    outer,receipt,summary,inner,child,config,result=[meta.read(p) for p in (job/'launch.json',job/'receipt.json',job/'worker/result.json',active/'launch.json',active/'receipt.json',active/'config.json',active/'result.json')]
    require(meta.read(job/'job.json',review['GPU_MF'])==manifest and outer['source_sha256']==manifest['source_sha256']
      and outer['job_sha256']==review['GPU_MF']['sha256'] and archive['job_label']==manifest['label']==receipt['label']==job.name,
      'Actual canonical MF/job alias/source/label closure')
    require(receipt['exit_code']==0 and not receipt.get('timed_out') and not receipt.get('resource_violation') and receipt['reason']=='completed'
      and 0<receipt['wall_seconds']<=plan['budget']['queue_seconds'] and child['exit_code']==0,'Actual bounded C0 before success readout')
    command=[p.replace('{output}',str(job/'worker')) for p in manifest['command']]
    require(outer['command']==receipt['command']==command and inner['command']==child['command']==[p.replace('{child_output}',str(active)) for p in plan['held_commands']['child']]
      and inner['controller_pid']==outer['pid'] and config['outer_job']==str(job)
      and inner['outer_plan_sha256']==config['outer_plan_sha256']==child['plan_SHA256']==review['GPU_AP']['sha256']
      and result['uuids']==inner['uuids']==outer['uuids']==plan['GPU_UUIDs']
      and manifest['gpus']==outer['gpus']==receipt['gpus']==list(range(6))
      and manifest['cpu_threads']==24 and manifest['worker_threads']==4 and manifest['max_ram_gib']==180
      and manifest['timeout_seconds']==plan['budget']['queue_seconds'] and manifest['max_gpu_memory_mib']==plan['budget']['GPU_memory_MiB'],
      'All6 inherited actual argv/UUID/physical resources')
    N=result['measured_loop']['updates'];e=counts(N)
    require(summary['status']=='CONTINUOUS_CURRENT_MLP_COHORT_COMPLETED_ALL_QUALIFICATION_HELD'
      and summary['productive_Adam_updates']==N and summary['warmup_reset_preserved']
      and summary['GPU_activation_storage'] and summary['layer_sharded_raw_storage'] and summary['inner_MLP_checkpoint_bypassed']
      and summary['original_final_CPU_casts_preserved'] is False and summary['order']==['candidate'],'Actual cohort summary')
    require((mode=='integration' and N==6) or mode=='sustained','Exact allbatch6 finish or first600s completion')
    require(result['model']=='31b' and result['workload']=='SFT' and result['world_size']==6 and result['trajectory']
      and result['profiled_repetition'] is None and result['full_adapter_export'] and 'heldout_quality' not in result
      and result['source_sha256']==plan['selected_worker_sha256'] and result['inputs_sha256']==plan['original_corpus']['sha256']
      and result['checkpoint_header_sha256']==plan['checkpoint_identity']['header_sha256']
      and result['checkpoint_bytes']==plan['checkpoint_identity']['bytes'],'Original corpus/checkpoint and no profiler/capture/evaluation')
    namespace={'ROOT':ROOT,'require':require,'pathlib':pathlib,'JOB':job,'MF_SHA':review['GPU_MF']['sha256']}
    witness=retained(meta,review['lease_provider'],'validate_witness',namespace)
    state=retained(meta,review['state_descriptor_provider'],'state_descriptors',namespace)
    prior_runtime=meta.pinned(plan['current_MLP_prerequisites']['runtime'])
    prior_ap_path=H/'sft31-current-sharded-MLP-replay-resume-20261010-admitted-plan-v1.json'
    prior_ap=meta.pinned(prior_runtime['actual_metadata'][str(prior_ap_path)])
    prior_result_path=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/prior_ap['job_label']/'worker/candidate/result.json'
    prior_refs=[ref for path,ref in prior_runtime['actual_metadata'].items() if path==str(prior_result_path)]
    require(len(prior_refs)==1,'One actual current arithmetic prerequisite result')
    prior_result=meta.pinned(prior_refs[0])
    require(all(result[k]==prior_result[k] for k in ('lora_rank','lora_alpha','precision','attention','activation_storage','checkpoint_cache','native_prepared_cache','native_host_input_cache','softmax','assignment','example_order')),
            'Same current arithmetic/LoRA/layout/assignment and precision objective')
    perrank=[];initials=[];allrows=[];boundaries=[];executed_witnesses=[]
    for rank,actual in enumerate(result['per_rank']):
        runtime,startup,boot,raw,attention,grouped,ready,mlpreceipt,descriptor=[meta.read(active/name) for name in (
           f'packed-retention-rank{rank}.json',f'lease-startup-rank{rank}.json',f'rank{rank}.boot.json',f'raw-resident-route-rank{rank}.json',
           f'GPU-accum-update1-backward-rank{rank}.json',f'GPU-accum-update1-grouped-binding-rank{rank}.json',f'GPU-accum-update1-ready-rank{rank}.json',
           f'inner-MLP-checkpoint-bypass-rank{rank}.json',f'rank{rank}.training-state.json')]
        require(runtime['rank']==startup['rank']==boot['rank']==actual['rank']==rank and runtime['completed'] and runtime['endpoint_updates']==N
          and runtime['maximum_endpoint_updates']==startup['endpoint_updates']==512
          and runtime['executed_SFT_source_sha256']==plan['source_check']['executed_training_source_sha256']
          and runtime['entry_sha256']==startup['entry_sha256']==plan['source_sha256'][str(H/(P+'worker-v3.py'))]
          and runtime['plan_sha256']==startup['plan_sha256']==review['GPU_AP']['sha256']
          and runtime['source_sha256']==plan['source_sha256'] and runtime['Torch_threads']==4
          and runtime['actual_UUID'].removeprefix('GPU-').lower()==plan['GPU_UUIDs'][rank].removeprefix('GPU-').lower(),
          'ActualN vs admitted maximum512, c1f source, worker/CPU/math/UUID')
        require(runtime['queue_ancestor_lease_witness']==startup['queue_ancestor_lease_witness'] and boot['token']==config['token'],'Actual inherited rank startup/boot')
        witness(runtime['queue_ancestor_lease_witness'],boot,inner,outer,plan,{p:r['sha256'] for p,r in meta.pins.items()})
        rows=trajectory(actual,plan,N);allrows.append(rows[1:]);initials.append(actual['initial_adapter_sha256'])
        require(actual['initial_adapter_sha256']==prior_result['per_rank'][rank]['initial_adapter_sha256']
                and actual['parameter_names']==prior_result['per_rank'][rank]['parameter_names'],'Actual earned commoninitial220 and complete parameter namespace')
        executed_witnesses.extend(meta.pins[str((active/name).resolve())] for name in (f'packed-retention-rank{rank}.json',f'inner-MLP-checkpoint-bypass-rank{rank}.json'))
        r=actual['sustained'];require(r['counts']=={'outer_entries':e['outer'],'private_VJPs':e['VJP'],'raw_gathers':e['gathers'],'phase_entries':e['phases'],'strict_regions':e['strict'],'attention_backward_calls':e['backwards'],'False5_backward_returns':e['backwards'],'regions_restored_before_accumulation':e['restores']} and r['updates']==N and r['controls']==N+1 and r['quality_qualified'] is False and r['sustained_MFU_qualified'] is False,'Actual sharedN and controls')
        boundaries.append(r)
        require(attention['completed_update1_export'] and not attention['observer_instrumentation'] and attention['training_updates_expected']==N
          and not attention['cleanup_errors'] and not attention['primary_failure_retained'] and attention['all_owned_class_and_flags_restored']
          and len(attention['strict_scopes'])==1,'One completed owned strict scope')
        strict=attention['strict_scopes'][0]
        require(strict['strict_region_counts']==e['strict'] and strict['complete_backward_calls']==strict['False5_complete_backward_returns']==e['backwards']
          and strict['regions_restored_before_accumulation']==e['restores'] and strict['flags_final']==runtime['final_flags']==[False]*5
          and strict['registry_restored'] and strict['native_class_unchanged'] and strict['class_backward_restored']
          and not strict['cleanup_errors'] and runtime['original_native_methods_restored']
          and strict['CUBLAS_WORKSPACE_CONFIG'] is None and strict['CUBLAS_environment_unchanged']
          and strict['source_inverse']['complete_accumulators_staged_to_CPU_before_original_final_casts'] is False
          and strict['source_inverse']['candidate_source_path']==plan['GPU_return_update1']['candidate']['path'],
          'ActualN strict False5 return/restore and unchanged c98 cohort')
        cache=runtime['original_native_final_cache'];g=grouped['stats']
        require(cache['GPU_current_layer_bytes']==cache['CPU_input_layout_bytes']==cache['GPU_projection_entries']==0
          and cache['GPU_peak_layer_bytes']<=306561024 and grouped['completed'] and g['MLP_methods_restored']
          and g['reuse']['methods_restored'] and g['reuse']['retained_cache_empty_after_close']
          and grouped['binding_sha256']==plan['grouped_forward_reuse']['binding']['sha256']
          and ready['raw_owner_bytes']==LOCAL and ready['grouped_MLP_bindings']==60,'Native/grouped cache alias cleanup')
        ls=layer(raw,N);mlp(mlpreceipt,rank,N);state(descriptor,rank,actual['parameter_names'])
        cap=(plan['budget']['GPU_memory_MiB'][str(rank)]-1024)*2**20
        require(runtime['allocator_cap_bytes']==cap and 0<runtime['peak_allocated_bytes']<=runtime['peak_reserved_bytes']<=cap
          and runtime['peak_RSS_bytes']<=180*2**30,'Per-board allocator/host limits')
        tensor=active/f'rank{rank}.training-state.safetensors';require(tensor.is_file(),'Terminal state stat only')
        perrank.append({'rank':rank,'UUID':plan['GPU_UUIDs'][rank],'actual_updates':N,'layer':ls,'strict_counts':e['strict'],
          'peak_allocated_bytes':runtime['peak_allocated_bytes'],'peak_reserved_bytes':runtime['peak_reserved_bytes'],
          'initial220_sha256':actual['initial_adapter_sha256'],'state_stat_bytes':tensor.stat().st_size,
          'terminal_finite_values':None,'terminal_state_scalar_values':None})
    require(len(perrank)==6 and initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']],'Allsix rank-specific initial220 shards exactly match corresponding retained control ranks')
    require(archive['actual_all6_executed_source_witnesses']==executed_witnesses,'Actual twelve packed-retention/MLP source witnesses already closed by root')
    require(len({r['start']['root_utc_ns'] for r in boundaries})==1,'Shared actual root UTC boundary')
    starts={r['start']['root_monotonic_ns'] for r in boundaries};require(len(starts)==1,'Actual shared root start')
    start=starts.pop();end=max(r['end']['local_post_control_monotonic_ns'] for r in boundaries);seconds=(end-start)/1e9
    require(result['measured_loop']['seconds']==seconds and 0<seconds<=plan['sustained_runtime']['productive_seconds_max'],'Full all-rank post-control interval')
    clocks=[rows[-1]['root_complete_nanoseconds'] for rows in allrows];require(len(set(clocks))==1,'Root stop clock shared')
    require(mode=='integration' or (clocks[0]>=600*10**9 and (N==1 or allrows[0][-2]['root_complete_nanoseconds']<600*10**9)),'First completed update at600s')
    energy=result['measured_loop']['board_energy'];require(energy['start_monotonic_ns']==start and energy['end_monotonic_ns']==end and energy['seconds']==seconds
        and set(energy['per_gpu'])==set(energy['sample_counts'])==set(plan['GPU_UUIDs']) and energy['max_gap_seconds']==2.0 and sum(energy['sample_counts'].values())<=24000,'Matching six-board sampled-energy interval')
    usable=all(v['joules'] is not None for v in energy['per_gpu'].values())
    require((energy['joules']==sum(v['joules'] for v in energy['per_gpu'].values()) if usable else energy['joules'] is None)
        and all(v['joules'] is None or v['coverage_fraction']>=.999 for v in energy['per_gpu'].values()),'Measured coverage; missing remains unknown')
    work=sum(r['useful_model_training_flops_estimate'] for rows in allrows for r in rows)
    tokens=sum(r['global_input_tokens'] for r in allrows[0]);targets=sum(r['global_target_tokens'] for r in allrows[0])
    loop=result['measured_loop'];require(loop['useful_model_training_flops_estimate_total']==work and loop['input_tokens']==tokens and loop['target_tokens']==targets
      and loop['input_tokens_per_second']==tokens/seconds and loop['estimated_mfu_pct_of_nominal_dense_bf16']==100*work/seconds/1124100000000000,
      'Original useful work, global tokens once, full six-board peak denominator')
    require(child['whole_child_wall_seconds']<=plan['budget']['child_seconds'] and summary['controller_seconds']<=plan['budget']['controller_seconds']
      and summary['peak_tree_RSS_bytes']<=180*2**30 and all(summary['peak_board_increment_MiB'][str(i)]<=plan['budget']['GPU_memory_MiB'][str(i)] for i in range(6)),'Wholechild/controller/board/host caps')
    artifacts=sum(p.stat().st_size for p in (job/'worker').rglob('*') if p.is_file());require(artifacts<=2**30,'1GiB final artifacts')
    return {'schema':'sft31_actual_continuous_runtime_metadata_v2','runtime_metadata_closure_passed':True,'job_label':job.name,'mode':mode,
      'actual_productive_updates':N,'actual_original_batch_indices':[(i%6) for i in range(N)],'executed_training_source_sha256':plan['source_check']['executed_training_source_sha256'],
      'source_runtime_counts_and_cleanup_passed':True,'per_rank':perrank,'measured_loop':loop,'whole_child_wall_seconds':child['whole_child_wall_seconds'],
      'whole_child_board_energy':child['complete_child_board_energy'],'outer_queue_wall_seconds':receipt['wall_seconds'],
      'postrun_source_archive_closure':review['postrun_source_archive_closure'],'GPU_AP':review['GPU_AP'],'GPU_MF':review['GPU_MF'],
      'actual_evidence':meta.pins,'metadata_source_bytes':meta.bytes,'state_finite_values':None,'qualification':QUAL,
      'DRAM_bandwidth':None,'PCIe_bandwidth':None,'P2P_bandwidth':None,'source_registry_or_archive_rehash_bytes':0,'tensor_payload_bytes':0,
      'scope':'Actual counts and complete continuous interval only. No numerical/pilot/controlled-speed/broad-quality/sustained-MFU promotion; separate fresh finite pass required.'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--root-review',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"GPU_calls":0,"tensor_payload_bytes":0}');return
    require(args.root_review and args.output and not args.output.exists(),'Root-bound append-only reader')
    require(os.sched_getaffinity(0)=={COST['CPU']} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'Bounded CPU-only runtime')
    resource.setrlimit(resource.RLIMIT_AS,(COST['RAM_bytes'],COST['RAM_bytes']));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Metadata90s')));signal.alarm(90)
    start=time.monotonic();meta=Metadata();review=meta.read(args.root_review)
    require(review['source_review_passed'] and review['cost']==COST and hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==review['reader']['sha256'],'Actual pinned reader/cost before any evidence')
    result=close(review,meta);result.update(created_utc=datetime.now(timezone.utc).isoformat(),CPU_seconds=time.monotonic()-start,GPU_calls=0,framework_imports=0)
    body=json.dumps(result,separators=(',',':'),allow_nan=False)+'\n';require(len(body.encode())<=COST['report_bytes'],'Bounded readout')
    with args.output.open('x') as stream:stream.write(body)
    signal.alarm(0);print(json.dumps({k:result[k] for k in ('runtime_metadata_closure_passed','actual_productive_updates','CPU_seconds','metadata_source_bytes')}))

if __name__=='__main__':main()
