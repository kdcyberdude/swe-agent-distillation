"""Root-admitted strict counterpart closure; small reports, headers and Adam scalars."""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-raw-q59-localization-resume-20261010-'


def require(ok, message):
    if not ok: raise ValueError(message)


def analyze(plan):
    require(plan['root_authorized'] and plan['default_off'] is False, 'Explicit CPU closure admission')
    require(os.sched_getaffinity(0) == {43}, 'CPU43 only')
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == plan['reader_sha256'], 'Exact admitted reader')
    cache, total = {}, 0
    def get(path):
        nonlocal total
        name = str(path)
        if name not in cache:
            require(name in plan['metadata_sha256'] and Path(name).stat().st_size <= 8 * 2**20, 'Bounded admitted report')
            data = Path(name).read_bytes(); total += len(data)
            require(total <= 32 * 2**20 and hashlib.sha256(data).hexdigest() == plan['metadata_sha256'][name], 'Exact report pin and32MiB bound')
            cache[name] = json.loads(data)
        return cache[name]
    helper_path = HERE / (PREFIX + 'raw-fixture-readout-preparation-v1.py')
    require(hashlib.sha256(helper_path.read_bytes()).hexdigest() == plan['header_helper_sha256'], 'Existing bounded header/scalar reader')
    spec = importlib.util.spec_from_file_location('strict_closure_original_header_reader', helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    mode = plan['mode']; require(mode in ('control', 'candidate'), 'Protected arm')
    job, ap_path, mf_path = (Path(plan[k]) for k in ('job', 'AP', 'MF'))
    ap, mf, closed, outer = (get(p) for p in (ap_path, mf_path, job/'receipt.json', job/'launch.json'))
    require(closed['exit_code'] == 0 and closed['reason'] == 'completed' and not closed['timed_out'], 'Actual complete queued job')
    require(get(job/'job.json') == mf and outer['job_sha256'] == plan['metadata_sha256'][str(mf_path)], 'MF/job/launch hash joins')
    require(outer['source_sha256'] == mf['source_sha256'] == {**ap['source_sha256'], str(ap_path): plan['metadata_sha256'][str(ap_path)]}, 'Exact AP registry plus AP only')
    for path, sha in ap['source_sha256'].items():
        with Path(path).open('rb') as stream: require(hashlib.file_digest(stream, 'sha256').hexdigest() == sha, 'Fresh actual source: '+path)
    entry = ap['held_commands']['controller'][1]
    require(entry == plan['entry'] and ap['source_sha256'][entry] == plan['entry_sha256'], 'Actual frozen strict entry')
    command = [str(ROOT/'benchmarks/.venv/bin/python'), entry, '--run', '--plan', str(ap_path), '--output', str(job/'worker')]
    require(closed['command'] == outer['command'] == command and mf['command'] == command[:-1]+['{output}'], 'Actual concrete controller output')
    require(closed['label'] == mf['label'] == ap['job_label'] == job.name and closed['gpus'] == mf['gpus'] == outer['gpus'] == list(range(6)) and outer['uuids'] == ap['GPU_UUIDs'] and 0 < closed['wall_seconds'] <= 240, 'Fullsix UUIDs/time bound')
    stat = Path(ap['checkpoint_identity']['path']).stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == ap['checkpoint_identity']['stat'], 'Immutable checkpoint stat')
    baseline = get(plan['baseline_readout']); baseline_ap = get(baseline['controller_AP']['path'])
    require(baseline['actual_CUDA_fixture_eligible'] and all(baseline['gates'].values()) and ap['checkpoint_identity'] == baseline_ap['checkpoint_identity'], 'Earned same checkpoint/source contract')
    baseline_meta = get(baseline['metadata']['path']); baseline_arm = Path(baseline['metadata']['path']).parent.parent
    arm = job/'worker'/mode
    inner, receipt, result, config = (get(arm/n) for n in ('launch.json','receipt.json','result.json','config.json'))
    child = [str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',entry,'--run','--plan',str(ap_path),'--mode',mode,'--output',str(arm)]
    require(inner['command'] == receipt['command'] == child and inner['controller_pid'] == outer['pid'] and inner['outer_plan_sha256'] == receipt['plan_SHA256'] == plan['metadata_sha256'][str(ap_path)] and receipt['exit_code'] == 0 and 0 < receipt['whole_child_wall_seconds'] <= 180, 'Actual child/source/whole lifetime')
    require(receipt['mode'] == config['mode'] == mode and config['outer_job'] == str(job) and config['outer_plan_sha256'] == plan['metadata_sha256'][str(ap_path)] and result['trajectory'] and result['full_adapter_export'] and result['diagnostic_timing'] and result['profiled_repetition'] is None and result['world_size'] == 6, 'Original export/instrumented update')
    require(result['measured_loop']['updates'] == 1 and result['measured_loop']['input_tokens'] == 9581 and result['measured_loop']['target_tokens'] == 417, 'Original useful work')
    lease = Path(plan['lease_validator']['path']); source = lease.read_text()
    require(hashlib.sha256(source.encode()).hexdigest() == plan['lease_validator']['sha256'], 'Original lease validator')
    function = next(x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == 'validate_witness')
    namespace = dict(ROOT=ROOT, JOB=job, MF_SHA=plan['metadata_sha256'][str(mf_path)], pathlib=__import__('pathlib'), require=require)
    exec(compile(ast.Module(body=[function],type_ignores=[]), str(lease), 'exec'), namespace)
    summaries, header_bytes = [], 0
    for rank in range(6):
        runtime, startup, boot, ready, group, cleanup, state, rows, strict = (get(arm/n) for n in (f'packed-retention-rank{rank}.json',f'lease-startup-rank{rank}.json',f'rank{rank}.boot.json',f'raw-original6-ready-rank{rank}.json',f'raw-original6-grouped-binding-rank{rank}.json',f'q59-hook-cleanup-rank{rank}.json',f'rank{rank}.training-state.json',f'rank{rank}.json',f'strict-attention-backward-rank{rank}.json'))
        require(all(v['rank'] == rank for v in (runtime,startup,boot,ready,group,cleanup,state,rows,strict)) and runtime['completed'] and runtime['mode'] == startup['mode'] == mode and runtime['endpoint_updates'] == startup['endpoint_updates'] == 1, 'Allsix actual complete ranks')
        require(runtime['plan_sha256'] == startup['plan_sha256'] == plan['metadata_sha256'][str(ap_path)] and runtime['entry_sha256'] == startup['entry_sha256'] == plan['entry_sha256'] and runtime['source_sha256'] == ap['source_sha256'] and runtime['executed_SFT_source_sha256'] == plan['generated_SFT_sha256'] and runtime['queue_ancestor_lease_witness'] == startup['queue_ancestor_lease_witness'] and boot['token'] == config['token'], 'Actual generated source/boot joins')
        namespace['validate_witness'](runtime['queue_ancestor_lease_witness'],boot,inner,outer,ap,plan['metadata_sha256'])
        cap = (ap['budget']['GPU_memory_MiB'][str(rank)]-1024)*2**20
        require(runtime['allocator_cap_bytes'] == cap and 0 < runtime['peak_allocated_bytes'] <= runtime['peak_reserved_bytes'] <= cap and runtime['peak_RSS_bytes'] <= 208*2**30 and runtime['actual_UUID'].removeprefix('GPU-') == ap['GPU_UUIDs'][rank].removeprefix('GPU-') and runtime['Torch_threads'] == 4, 'Original memory/thread/UUID caps')
        require(runtime['original_native_methods_restored'] and runtime['final_flags'] == [False]*5 and not runtime['fresh_initial_and_final_NLL'], 'Original class/flags cleanup; no quality waiver')
        require(ready['phase'] == group['phase'] == 'training' and ready['grouped_MLP_bindings'] == 60 and ready['raw_owner_bytes'] == (0 if mode == 'control' else helper.RAW_BYTES) and group['completed'] and group['original_percall_BF16_input_VJP'], 'Original lifetime/ownership route')
        if mode == 'candidate':
            route = get(arm/f'raw-resident-route-rank{rank}.json'); stats = route['stats']
            require(route['completed'] and stats['native_removed'] == stats['raw_misses'] == 410 and stats['FSDP_native_weights'] == 0 and stats['trainable_parameter_objects'] == 220 and stats['full_raw_preload_completed'] and stats['head_alias'] and stats['raw_cap_bytes'] == stats['raw_peak_bytes'] == stats['final_raw_bytes_before_close'] == helper.RAW_BYTES and stats['owned_raw_released'] and stats['methods_restored'] and stats['init_state_names_preserved'] and stats['raw_identity_guard_calls'] > 0 and stats['remaining_sentinel_calls'] > 0, 'Raw410 owner cleanup/sentinels')
        reuse, cache_final = group['stats']['reuse'], runtime['original_native_final_cache']
        require(group['stats']['MLP_methods_restored'] and reuse['methods_restored'] and reuse['retained_cache_empty_after_close'] and reuse['maximum_retained_sibling_bytes'] <= 44040192 and cache_final['GPU_current_layer_bytes'] == cache_final['CPU_input_layout_bytes'] == cache_final['GPU_projection_entries'] == 0, 'All owned grouped/native caches released')
        require(cleanup['completed_original_update_export'] and cleanup['all_observers_restored'] and not cleanup['cleanup_errors'] and not cleanup['primary_failure_retained'], 'Actual observer restoration')
        require(strict['mode'] == mode and strict['completed_original_update_export'] and strict['all_owned_class_and_flags_restored'] and not strict['cleanup_errors'] and not strict['primary_failure_retained'] and len(strict['strict_scopes']) == 1 and not any(strict['qualification'].values()), 'Actual strict owned scope close')
        scope = strict['strict_scopes'][0]; counts = scope['strict_region_counts']
        require(scope['rank'] == rank and scope['mode'] == mode and scope['completed'] and scope['class_backward_restored'] and scope['flags_final'] == [False]*5 and scope['CUBLAS_WORKSPACE_CONFIG'] is None and scope['CUBLAS_environment_unchanged'] and not scope['secondary_errors'] and counts['warmup'] > 0 and counts['productive'] > 0 and scope['regions_restored_before_CPU_accumulation'] == sum(counts.values()) and scope['complete_backward_calls'] == scope['False5_complete_backward_returns'] > 0 and scope['source_inverse']['whole_one_seam_inverse'], 'Actual strict warmup/productive counts/False5 returns; no grid claim')
        actual = result['per_rank'][rank]; expected = get(baseline_arm/f'rank{rank}.training-state.json')
        require(actual['initial_adapter_sha256'] == baseline['per_rank'][rank]['commoninitial220_sha256'] and actual['parameter_names'] == state['parameter_names'] == expected['parameter_names'] and len(state['parameter_names']) == 220 and state['tensors'] == expected['tensors'] and len(state['tensors']) == 880, 'Common initial220 and logical state shape; final bytes not gated')
        require(rows['rows'] == actual['rows'] and len(rows['rows']) == 2 and all(row['repetition'] == i and row['warmup'] == (i==0) and row['batch_index'] == 0 and row['batch_sha256'] == baseline_meta['step']['batch_sha256'] and row['global_target_tokens'] == 417 and row['optimizer_step'] == 1 and row['nonzero_lora_a_gradient_count'] == 0 and math.isfinite(row['global_loss_contribution']) and math.isfinite(row['adapter_grad_norm']) for i,row in enumerate(rows['rows'])), 'Original warmup/reset/update1 finite schedule')
        require(scope['productive_step'] == dict(repetition=1,batch_index=0,batch_sha256=baseline_meta['step']['batch_sha256'],initial_adapter_sha256=actual['initial_adapter_sha256'],global_target_tokens=417), 'Strict productive same step')
        state_path = arm/f'rank{rank}.training-state.safetensors'; entries, base, header_sha = helper.header(state_path)
        require(set(entries) == set(state['tensors']) and all(entries[k]['shape'] == v['local_shape'] and entries[k]['dtype'] == {'torch.bfloat16':'BF16','torch.float32':'F32'}[v['dtype']] for k,v in state['tensors'].items()), '880 actual state headers')
        helper.verify_steps(state_path,entries,base); header_bytes += base+880
        summaries.append(dict(rank=rank,commoninitial220_sha256=actual['initial_adapter_sha256'],Adamstep1_scalars=220,strict_counts=counts,backward_calls=scope['complete_backward_calls'],strict_scope_restored=True,productive_gradient_sha256=rows['rows'][1]['gradient_sha256'],productive_gradient_norm=rows['rows'][1]['adapter_grad_norm']))
    meta_path = arm/'q59-localization/rank3.json'; meta = get(meta_path); payload = Path(meta['payload']['path'])
    require(meta['rank'] == 3 and meta['mode'] == mode and meta['completed'] and meta['observers_restored'] and meta['step'] == baseline_meta['step'] and payload == arm/'q59-localization/rank3.safetensors' and payload.stat().st_size == meta['payload']['bytes'] <= 512*2**20, 'Actual original fixture location/step/producer')
    entries, base, header_sha = helper.header(payload); expected = {}
    require(set(meta['records']) == set(baseline_meta['records']) and len(meta['records']) == 4, 'Original four chunks')
    for key, record in meta['records'].items():
        prior = baseline_meta['records'][key]
        require(all(record[x] == prior[x] for x in ('name','part','row_range','spec')) and record['backward_completed'] and record['B_zero'] and record['LoRA_scaling'] == 2 and set(record['tensors']) == set(prior['tensors']), 'Original modules/chunks/LoRA contract')
        for name,tensor in record['tensors'].items():
            require(tensor['dtype'] == prior['tensors'][name]['dtype'] == 'torch.bfloat16' and tensor['shape'] == prior['tensors'][name]['shape'] and tensor['device'] == 'cuda:3' and len(tensor['represented_sha256']) == 64, 'Original represented BF16 geometry')
            expected[key+'|'+name] = tensor['shape']
    require(set(entries) == set(expected) and all(entries[k]['dtype'] == 'BF16' and entries[k]['shape'] == shape for k,shape in expected.items()) and meta['represented_value_bytes'] == sum(math.prod(x)*2 for x in expected.values()) == 498404480, 'Actual28 complete fixture tensor headers')
    require(all(v['whole_backward_inverse'] and not v['extra_decode_or_saved_tensor_unpack'] and v['original_matmul_and_validation_unchanged'] for v in meta['source_inverses']), 'Frozen observer whole original inverse')
    artifact_bytes = sum(p.stat().st_size for p in job.rglob('*') if p.is_file())
    require(artifact_bytes <= 1536*2**20, 'Whole retained job1.5GiB cap')
    return dict(status='CLOSED_STRICT_'+mode.upper()+'_Q59_Q58_FIXTURE_RUNTIME_ELIGIBLE',actual_CUDA_fixture_eligible=True,mode=mode,gates={k:True for k in ('source_and_leases','common_initial220','warmup_reset_update1_Adam','strict_counts_flags_class_restoration','observer_and_owner_cleanup','checkpoint_identity','header_completeness_and_producer_finite','original_module_and_LoRA_contract')},per_rank=summaries,metadata=dict(path=str(meta_path),sha256=plan['metadata_sha256'][str(meta_path)]),payload=meta['payload'],AP=dict(path=str(ap_path),sha256=plan['metadata_sha256'][str(ap_path)]),MF=dict(path=str(mf_path),sha256=plan['metadata_sha256'][str(mf_path)]),outer_receipt=closed,logical_metadata_bytes=total,header_and_Adam_scalar_bytes=header_bytes+base,job_artifact_bytes=artifact_bytes,finite_scope='Source-bound producer declarations; independent represented values not read.',payload_integrity_scope='Whole payload producer SHA only; actual values/hash comparison remains pending.',actual_kernel_grid=None,whole_training_repeatability=None,qualification=helper.QUALIFICATION)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--run',action='store_true'); parser.add_argument('--plan',type=Path); parser.add_argument('--output',type=Path); args=parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_GPU_array_calls":0}')
    else:
        require(args.plan and args.output and not args.output.exists(),'New root admitted CPU output')
        signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('CPU closure30s')));signal.alarm(30)
        started=time.monotonic(); result=analyze(json.loads(args.plan.read_text()));result['CPU_readout_seconds']=time.monotonic()-started
        body=json.dumps(result,indent=2,allow_nan=False)+'\n';require(len(body)<1024*2**10,'Scalar report1MiB cap')
        with args.output.open('x') as stream:stream.write(body)
        signal.alarm(0)
