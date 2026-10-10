"""Default-off original6 metadata closure; never open tensor files."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pathlib
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-GPU-accum-original6-resume-20261010-"
PREP = HERE / (PREFIX + "preparation-v1.json")
PROVIDER = HERE / "sft31-current-raw-resident-original6-training-readout-resume-20261009-reader-v1.py"
QUALIFICATION = dict.fromkeys(("numerical", "pilot", "performance", "broader_quality", "sustained", "time_to_equivalent_quality", "hardware_limit"), False)
COST = {"CPU": 44, "math_threads": 1, "RAM_bytes": 512 * 2**20, "wall_seconds": 90,
        "metadata_source_bytes": 128 * 2**20, "tensor_payload_bytes": 0, "report_bytes": 2**20}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def unique(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, "Duplicate JSON key")
        value[key] = item
    return value

class Metadata:
    def __init__(self):
        self.bytes, self.values, self.pins = 0, {}, {}
    def read(self, path, expected=None):
        path = Path(path).resolve()
        require(path.is_relative_to(ROOT) and path.suffix in ('.json', '.py'), "Named local source/JSON only")
        key = str(path)
        if key not in self.values:
            before = path.stat()
            require(before.st_size <= 4 * 2**20, "One small metadata/source file")
            self.bytes += before.st_size
            require(self.bytes <= COST['metadata_source_bytes'], "Whole logical metadata/source budget")
            data = path.read_bytes()
            after = path.stat()
            require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
                    (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), "Metadata changed during read")
            self.pins[key] = {'path':key, 'bytes':len(data), 'sha256':hashlib.sha256(data).hexdigest()}
            self.values[key] = json.loads(data, object_pairs_hook=unique) if path.suffix == '.json' else data.decode()
        if expected is not None:
            require(self.pins[key]['sha256'] == expected['sha256']
                    and (not 'bytes' in expected or self.pins[key]['bytes'] == expected['bytes']), "Exact small evidence pin")
        return self.values[key]
    def pinned(self, ref):
        return self.read(ref['path'], ref)

def witness_function(meta, expected):
    source = meta.read(PROVIDER, {'sha256':expected})
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'validate_witness')
    scope = {'ROOT':ROOT, 'require':require, 'pathlib':pathlib}
    return node, scope

def state_descriptors(state, rank, names):
    require(state['format'] == 'sft_local_adapter_adam_state_v1' and state['rank'] == rank
            and state['world_size'] == 6 and state['parameter_names'] == names
            and len(names) == len(set(names)) == 220 and all('lora_' in name for name in names)
            and state['full_adapter_file'] == 'adapters.full.safetensors', "Exact exported local220 names/world6")
    wanted = {f'parameter_{i}' for i in range(220)} | {f'optimizer_{i}_{key}' for i in range(220) for key in ('step','exp_avg','exp_avg_sq')}
    require(set(state['tensors']) == wanted, "220 parameter plus660 Adam descriptors;880 total tensors")
    for i, name in enumerate(names):
        p = state['tensors'][f'parameter_{i}']
        require(p['parameter_name'] == name and p['dtype'] == 'torch.bfloat16'
                and p['distributed'] and p['placements'] == ['S(0)']
                and p['mesh_ranks'] == list(range(6)) and p['mesh_coordinate'] == [rank]
                and len(p['local_shape']) == len(p['global_shape']) == 2, "Local parameter shard descriptor")
        for key in ('step','exp_avg','exp_avg_sq'):
            r = state['tensors'][f'optimizer_{i}_{key}']
            require(r['parameter_name'] == name and r['optimizer_key'] == key, "Named original Adam descriptor")
            if key == 'step':
                require(r['dtype'] == 'torch.float32' and r['global_shape'] == r['local_shape'] == []
                        and r['distributed'] is False, "220 scalar-step descriptors; values unread")
            else:
                require({k:r[k] for k in p if k != 'parameter_name'} == {k:p[k] for k in p if k != 'parameter_name'}, "Original moment shard geometry")
    return True

def close(review, meta):
    prep = meta.read(PREP)
    plan, manifest = meta.pinned(review['GPU_AP']), meta.pinned(review['GPU_MF'])
    # Root admission hashes are reused; do not rehash hundreds of training sources.
    source_admission = meta.pinned(review['GPU_source_admission'])
    require(review['GPU_source_hashes_passed'] is True
            and source_admission['passed'] is True
            and source_admission['status'] == 'ACTUAL_ENTRY_QUEUE_NAMESPACE_AND_EXPANDED_COMMAND_PASS_RUNTIME_HELD'
            and source_admission['AP'] == review['GPU_AP'] and source_admission['MF'] == review['GPU_MF']
            and source_admission['source_count'] == len(manifest['source_sha256'])
            and review['source_hash_scope'] == 'reused_root_actual_pre_dispatch_source_hash_evidence',
            "Explicit pinned root predispatch source-hash evidence reuse")
    require(manifest['source_sha256'] == {**plan['source_sha256'], review['GPU_AP']['path']:review['GPU_AP']['sha256']}
            and plan['endpoint_updates'] == {'candidate':6} and plan['default_off'] is False
            and plan['dispatch_allowed'] is True and all(plan[k] == v for k,v in prep.items()
                if k not in ('default_off','dispatch_allowed','source_sha256','hold_reason')),
            "Protected original6 preparation and exact MF source registry")
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / plan['job_label']
    active = job / 'worker/candidate'
    outer, receipt = meta.read(job/'launch.json'), meta.read(job/'receipt.json')
    require(meta.read(job/'job.json') == manifest and outer['source_sha256'] == manifest['source_sha256']
            and outer['job_sha256'] == review['GPU_MF']['sha256'], "Actual queued immutable manifest/launch closure")
    command = [part.replace('{output}',str(job/'worker')) for part in manifest['command']]
    require(command == source_admission['expanded_command'] == outer['command'] == receipt['command']
            and receipt['label'] == manifest['label'] == job.name
            and manifest['kind'] == 'diagnostic' and manifest['diagnostic_timing'] is True
            and manifest['gpus'] == outer['gpus'] == receipt['gpus'] == list(range(6))
            and manifest['cpu_threads'] == 24 and manifest['worker_threads'] == 4
            and manifest['max_ram_gib'] == 180 and manifest['timeout_seconds'] == 300
            and manifest['max_gpu_memory_mib'] == plan['budget']['GPU_memory_MiB'], "Actual allsix command/resource cohort")
    if receipt['exit_code'] != 0 or receipt.get('timed_out') or receipt.get('resource_violation'):
        return {'status':'CLOSED_GPU_ACCUM_ORIGINAL6_RUNTIME_FAILURE_QUALIFICATION_UNKNOWN', 'runtime_metadata_closure_passed':False,
                'actual_outer_receipt':meta.pins[str(job/'receipt.json')], 'failure':{'exit_code':receipt['exit_code'],
                'reason':receipt.get('reason'),'resource_violation':receipt.get('resource_violation')},
                'limits':['Missing postfailure ranks/state are unknown; runtime failure is not a numerical quality rejection.']}
    require(receipt['reason'] == 'completed' and 0 < receipt['wall_seconds'] <= 300, "Closed successful bounded outer job")
    summary, inner, child, config, result = [meta.read(p) for p in (job/'worker/result.json',active/'launch.json',active/'receipt.json',active/'config.json',active/'result.json')]
    expected_child = [part.replace('{child_output}',str(active)) for part in plan['held_commands']['child']]
    require(inner['command'] == child['command'] == expected_child and child['exit_code'] == 0
            and inner['controller_pid'] == outer['pid'] and config['outer_job'] == str(job)
            and config['outer_plan_sha256'] == inner['outer_plan_sha256'] == child['plan_SHA256'] == review['GPU_AP']['sha256']
            and result['uuids'] == inner['uuids'] == outer['uuids'] == plan['GPU_UUIDs'], "Closed real child/outer/controller/UUID joins")
    require(summary['status'] == 'GPU_ACCUM_ORIGINAL6_COMPLETED_PENDING_FRESH_CPU_STATE_AND_TERMINAL_EQUIVALENCE'
            and summary['same_six_update_schedule'] and summary['productive_Adam_updates'] == 6
            and summary['warmup_reset_preserved'] and summary['GPU_accumulation_candidate']
            and summary['original_final_CPU_casts_preserved'] and summary['order'] == ['candidate'], "Truthful continuous original6 summary")
    ref = plan['GPU_accum_original6']['earned_R32_original6_runtime']
    old = meta.pinned(ref)
    old_result = meta.pinned(old['result'])
    old_active = Path(old['result']['path']).parent
    proof = meta.pinned(plan['source_check'])
    require(proof['passed'] and old['closure_passed'] and all(old['gates'].values()), "Earned source and old original6 closure")
    scope = result['measurement_scope']
    require(result['workload'] == 'SFT' and result['model'] == '31b' and result['world_size'] == 6
            and result['full_adapter_export'] and result['profiled_repetition'] is None
            and result['trajectory'] is True and result['diagnostic_timing'] is False
            and scope['measured_batch_indices'] == list(range(6)) and scope['warmup_batch_index'] == 0
            and scope['state_protocol'] == old_result['measurement_scope']['state_protocol']
            and result['inputs_sha256'] == old_result['inputs_sha256']
            and all(result[k] == old_result[k] for k in ('lora_rank','lora_alpha','precision','attention','activation_storage','checkpoint_cache','native_prepared_cache','native_host_input_cache','softmax','assignment','example_order'))
            and result['source_sha256'] == plan['selected_worker_sha256'], "Original objective/workload/warmup-reset source protocol")
    require(result['checkpoint_header_sha256'] == plan['checkpoint_identity']['header_sha256']
            and result['checkpoint_bytes'] == plan['checkpoint_identity']['bytes'], "Recorded checkpoint identity; no payload reads")
    schedule = plan['GPU_accum_original6']['schedule']
    require(result['measured_loop']['updates'] == 6 and result['measured_loop']['input_tokens'] == 58910
            and result['measured_loop']['target_tokens'] == 2365 and result['measured_loop']['useful_model_training_flops_estimate_total'] == 7229557560377344,
            "Exact original sixbatch useful-work numerator and token scope")
    require(review['lease_provider']['path'] == str(PROVIDER), "Exact retained lease validator source")
    node, bindings = witness_function(meta, review['lease_provider']['sha256'])
    bindings.update(JOB=job, MF_SHA=review['GPU_MF']['sha256'])
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(PROVIDER)+':unchanged_lease_validator','exec'), bindings)
    per_rank = []
    for rank in range(6):
        runtime, startup, boot, ready, grouped, raw, attention, state, rows = [meta.read(active/name) for name in (
            f'packed-retention-rank{rank}.json',f'lease-startup-rank{rank}.json',f'rank{rank}.boot.json',
            f'GPU-accum-original6-ready-rank{rank}.json',f'GPU-accum-original6-grouped-binding-rank{rank}.json',
            f'raw-resident-route-rank{rank}.json',f'GPU-accum-original6-backward-rank{rank}.json',f'rank{rank}.training-state.json',f'rank{rank}.json')]
        actual = result['per_rank'][rank]
        require(runtime['rank'] == startup['rank'] == boot['rank'] == actual['rank'] == rank
                and runtime['completed'] and runtime['mode'] == 'candidate'
                and runtime['endpoint_updates'] == startup['endpoint_updates'] == 6
                and runtime['entry_sha256'] == startup['entry_sha256'] == plan['source_sha256'][str(HERE/(PREFIX+'entry-v1.py'))]
                and runtime['executed_SFT_source_sha256'] == proof['training_source_sha256']
                and runtime['source_sha256'] == plan['source_sha256'] and runtime['Torch_threads'] == 4
                and runtime['plan_sha256'] == startup['plan_sha256'] == review['GPU_AP']['sha256']
                and runtime['actual_UUID'].removeprefix('GPU-') == plan['GPU_UUIDs'][rank].removeprefix('GPU-'), "Actual rank source/thread/UUID protocol")
        require(runtime['queue_ancestor_lease_witness'] == startup['queue_ancestor_lease_witness']
                and boot['token'] == config['token'], "Actual rank boot and existing ancestor lease witness")
        bindings['validate_witness'](runtime['queue_ancestor_lease_witness'],boot,inner,outer,plan,{p:r['sha256'] for p,r in meta.pins.items()})
        require(actual['initial_adapter_sha256'] == old['per_rank'][rank]['commoninitial220_sha256']
                and actual['parameter_names'] == old_result['per_rank'][rank]['parameter_names']
                and rows['rows'] == actual['rows'] and len(actual['rows']) == 7, "Same actual initial220 and warmup plus six real productive rows")
        for i,row in enumerate(actual['rows']):
            require(row['repetition'] == i and row['warmup'] is (i == 0) and not row['profiled']
                    and row['batch_index'] == max(0,i-1) and row['batch_sha256'] == schedule['batch_sha256'][max(0,i-1)]
                    and row['optimizer_step'] == max(1,i)
                    and row['global_input_tokens'] == schedule['global_input_tokens_by_batch'][max(0,i-1)]
                    and row['global_target_tokens'] == schedule['global_target_tokens_by_batch'][max(0,i-1)]
                    and (row['nonzero_lora_a_gradient_count'] == 0 if i <= 1 else row['nonzero_lora_a_gradient_count'] > 0) and math.isfinite(row['global_loss_contribution'])
                    and math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm'] > 0, "Genuine warmup reset/six continuous Adam/source first-gradient zero and later nonzero LoRA-A")
        require(attention['completed_original6_export'] and attention['all_owned_class_and_flags_restored']
                and not attention['cleanup_errors'] and not attention['primary_failure_retained']
                and not attention['observer_instrumentation'] and attention['training_updates_expected'] == 6
                and len(attention['strict_scopes']) == 1, "Complete owned attention lifecycle")
        strict = attention['strict_scopes'][0]
        require(strict['strict_region_counts'] == {'warmup':120,'productive':720}
                and strict['regions_restored_before_accumulation'] == 840
                and strict['complete_backward_calls'] == strict['False5_complete_backward_returns'] == 420
                and strict['registry_restored'] and strict['native_class_unchanged'] and strict['class_backward_restored']
                and strict['flags_final'] == runtime['final_flags'] == [False]*5
                and strict['CUBLAS_WORKSPACE_CONFIG'] is None and strict['CUBLAS_environment_unchanged']
                and strict['source_inverse']['accumulator_device'] == 'gpu'
                and strict['source_inverse']['complete_accumulators_staged_to_CPU_before_original_final_casts']
                and strict['source_inverse']['candidate_source_path'] == plan['GPU_accum_original6']['candidate']['path']
                and not strict['cleanup_errors'] and runtime['original_native_methods_restored'], "Actual120/720/420/840 GPU accumulation and flags/class/registry restoration")
        require(strict['productive_step']['initial_adapter_sha256'] == actual['initial_adapter_sha256']
                and strict['productive_step']['batch_sha256'] == schedule['batch_sha256'][0] and strict['productive_step']['global_target_tokens'] == 417, "Actual productive marker identity")
        cache, rawstats, groupstats = runtime['original_native_final_cache'], raw['stats'], grouped['stats']
        require(cache['GPU_current_layer_bytes'] == cache['CPU_input_layout_bytes'] == cache['GPU_projection_entries'] == 0
                and cache['GPU_peak_layer_bytes'] <= 306561024 and raw['completed']
                and rawstats['native_removed'] == rawstats['raw_misses'] == 410 and rawstats['FSDP_native_weights'] == 0
                and rawstats['trainable_parameter_objects'] == 220 and rawstats['head_alias'] and rawstats['full_raw_preload_completed']
                and rawstats['final_raw_bytes_before_close'] == 16473784320 and rawstats['owned_raw_released'] and rawstats['methods_restored']
                and grouped['completed'] and grouped['binding_sha256'] == plan['grouped_forward_reuse']['binding']['sha256']
                and groupstats['MLP_methods_restored'] and groupstats['reuse']['methods_restored']
                and groupstats['reuse']['retained_cache_empty_after_close'] and ready['raw_owner_bytes'] == 16473784320
                and ready['grouped_MLP_bindings'] == 60, "Raw410/grouped/native cache ownership cleanup")
        cap = (plan['budget']['GPU_memory_MiB'][str(rank)]-1024)*2**20
        require(runtime['allocator_cap_bytes'] == cap and 0 < runtime['peak_allocated_bytes'] <= runtime['peak_reserved_bytes'] <= cap
                and runtime['peak_RSS_bytes'] <= 180*2**30, "Actual allocator/RSS hard bounds")
        state_descriptors(state,rank,actual['parameter_names'])
        old_state = meta.read(old_active/f'rank{rank}.training-state.json')
        require(state == old_state, "Exact local state descriptor geometry/name contract; values remain unread")
        gradient_comparisons = [{'repetition':i,
            'reduced_gradient_SHA256':a['gradient_sha256'], 'earned_R32_reduced_gradient_SHA256':b['gradient_sha256'],
            'reduced_gradient_hash_equal_diagnostic':a['gradient_sha256'] == b['gradient_sha256'],
            'global_norm':a['adapter_grad_norm'], 'earned_R32_global_norm':b['adapter_grad_norm'],
            'global_norm_equal_diagnostic':a['adapter_grad_norm'] == b['adapter_grad_norm'],
            'productive_step_seconds_diagnostic':a['step_seconds']}
            for i,(a,b) in enumerate(zip(actual['rows'][1:], old_result['per_rank'][rank]['rows'][1:]),1)]
        require(len(gradient_comparisons) == 6, 'All six earned productive gradient/norm comparisons')
        tensor = active/f'rank{rank}.training-state.safetensors'
        require(tensor.is_file() and tensor.stat().st_size > 0, "Actual exported tensor-file presence, stat only")
        per_rank.append({'rank':rank,'initial220_exact':True,'productive_gradient_comparisons':gradient_comparisons,
            'all_six_reduced_gradient_hashes_equal_diagnostic':all(row['reduced_gradient_hash_equal_diagnostic'] for row in gradient_comparisons),
            'all_six_global_norms_equal_diagnostic':all(row['global_norm_equal_diagnostic'] for row in gradient_comparisons),
            'optimizer_steps_from_trajectory':[row['optimizer_step'] for row in actual['rows']],
            'later_nonzero_LoRA_A_counts':[row['nonzero_lora_a_gradient_count'] for row in actual['rows'][2:]],'parameter_descriptors':220,'Adam_descriptors':660,'total_exported_tensor_descriptors':880,
            'scalar_step_descriptors':220,'scalar_step_values':None,'state_descriptor_geometry_equal':True,
            'state_file_bytes_stat_only':tensor.stat().st_size,'state_file_SHA256':None,'state_finite_independently_verified':None,
            'peak_allocated_bytes':runtime['peak_allocated_bytes'],'peak_reserved_bytes':runtime['peak_reserved_bytes']})
    require(0 < child['whole_child_wall_seconds'] <= 270 and summary['controller_seconds'] <= 285
            and summary['peak_tree_RSS_bytes'] <= 180*2**30
            and all(summary['peak_board_increment_MiB'][str(i)] <= plan['budget']['GPU_memory_MiB'][str(i)] for i in range(6)), "Actual controller/child/RAM/board bounds")
    artifacts = sum(p.stat().st_size for p in (job/'worker').rglob('*') if p.is_file())
    require(artifacts <= 2**30, "Actual retained worker artifact bound")
    terminal = active/'adapters.full.safetensors'
    require(terminal.is_file() and terminal.stat().st_size > 0, "Actual full adapter export presence, stat only")
    return {'status':'CLOSED_GPU_ACCUM_ORIGINAL6_METADATA_RUNTIME_PASS_TENSOR_INTEGRITY_PENDING',
            'runtime_metadata_closure_passed':True,'per_rank':per_rank,'measured_loop_diagnostic':result['measured_loop'],
            'whole_child_wall_seconds_diagnostic':child['whole_child_wall_seconds'], 'complete_child_board_energy':child['complete_child_board_energy'],
            'terminal_file_bytes_stat_only':terminal.stat().st_size,'terminal_SHA256':None,
            'independent_tensor_finite_and_Adamstep6_values_passed':None,'terminal_byte_equivalence_to_earned_R32':None,
            'worker_artifact_bytes':artifacts,'root_source_admission':review['GPU_source_admission'],
            'source_hash_scope':review['source_hash_scope'], 'first_unreduced_local_gradient_divergence':None,
            'limits':['Original CPU24/math4 allocation matches earned original6, but runs differ in time/thermal state; no controlled speedup.',
                      'Exact reduced gradients are diagnostics; no state byte equality or numerical accuracy inference.',
                      'Adam1..6 is source/trajectory evidence;220 final scalar offsets/values per rank were not read.',
                      'Tensor finite checks in exporter are a producer source contract; no independent fresh payload validation.',
                      'No archives or full training-source rehash in reader; root predispatch hash evidence reused.',
                      'Old absolute attention errors remain; no quality/performance/sustained/hardware promotion.']}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--root-review',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"tensor_payload_bytes":0,"GPU_calls":0}')
        return
    require(args.root_review and args.output and not args.output.exists(), "Root review and append-only output")
    require(os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')), "Root CPU44 one thread, no CUDA")
    resource.setrlimit(resource.RLIMIT_AS,(COST['RAM_bytes'],COST['RAM_bytes']))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Declared90s metadata closure')))
    signal.alarm(COST['wall_seconds'])
    meta, began = Metadata(), time.monotonic()
    try:
        review = meta.read(args.root_review)
        meta.read(__file__, review['reader'])
        require(review['source_review_passed'] is True and review['cost'] == COST, "Exact source/cost root reader review")
        try:
            result = close(review,meta)
        except (ValueError,KeyError,FileNotFoundError) as error:
            result = {'status':'GPU_ACCUM_ORIGINAL6_METADATA_CLOSURE_HELD', 'runtime_metadata_closure_passed':False,
                      'failure':{'type':type(error).__name__,'message':str(error)},
                      'limits':['Missing or mismatched evidence is unknown; no numerical/quality rejection inferred.']}
        result.update(schema='GPU_accum_original6_metadata_runtime_closure_v1', closed_UTC=datetime.now(timezone.utc).isoformat(),
                      qualification=QUALIFICATION, actual_metadata=meta.pins, logical_metadata_source_bytes=meta.bytes,
                      tensor_payload_bytes_read=0, framework_imports=0, GPU_calls=0, CPU_seconds=time.monotonic()-began)
        require(not any(k in sys.modules for k in ('torch','numpy','transformers','safetensors')), "No framework imports")
        encoded = json.dumps(result,indent=2)+'\n'
        require(len(encoded.encode()) <= COST['report_bytes'], "Bounded compact report")
        with args.output.open('x') as stream:
            stream.write(encoded)
        print(json.dumps({'status':result['status'],'CPU_seconds':result['CPU_seconds'],'output':str(args.output)}))
    finally:
        signal.alarm(0)

if __name__ == '__main__':
    main()
