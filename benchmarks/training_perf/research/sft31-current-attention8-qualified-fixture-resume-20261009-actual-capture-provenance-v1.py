"""Bounded actual native-control provenance; attention payloads are never read."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import time
from datetime import datetime, timezone

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'sft31-current-attention8-qualified-fixture-resume-20261009-'
CAP = 'sft31-current-raw-local-and-attention-capture-resume-20261009-'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_native_attention_control_update1_capture_resume_20261009_v2'
CONTROL = JOB / 'worker/control'
EVIDENCE = {}
COUNTS = {'metadata_bytes': 0, 'source_hash_bytes': 0, 'header_bytes': 0, 'Adam_step_payload_bytes': 0,
          'attention_payload_values_or_hash_bytes': 0, 'other_tensor_payload_bytes': 0}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    path = Path(path)
    with path.open('rb') as stream:
        value = hashlib.file_digest(stream, 'sha256').hexdigest()
    COUNTS['source_hash_bytes'] += path.stat().st_size
    return value


def load(path):
    path = Path(path)
    raw = path.read_bytes()
    require(len(raw) <= 4 * 2**20, 'Bounded named metadata')
    COUNTS['metadata_bytes'] += len(raw)
    EVIDENCE[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def header(path):
    path = Path(path)
    with path.open('rb') as stream:
        prefix = stream.read(8)
        require(len(prefix) == 8, 'Complete header prefix')
        size = int.from_bytes(prefix, 'little')
        require(0 < size <= 4 * 2**20, 'Bounded header')
        raw = stream.read(size)
        require(len(raw) == size, 'Complete header')
    COUNTS['header_bytes'] += 8 + size
    require(COUNTS['header_bytes'] <= 16 * 2**20, 'Bounded total headers')
    doc = {k: v for k, v in json.loads(raw).items() if k != '__metadata__'}
    extents = []
    for v in doc.values():
        require(v['dtype'] in ('BF16', 'F32') and all(type(x) is int and x >= 0 for x in v['shape']), 'Dtype/shape')
        lo, hi = v['data_offsets']
        require(type(lo) is type(hi) is int and 0 <= lo <= hi, 'Offsets')
        require(hi - lo == math.prod(v['shape']) * {'BF16': 2, 'F32': 4}[v['dtype']], 'Tensor byte extent')
        extents.append((lo, hi))
    cursor = 0
    for lo, hi in sorted(extents):
        require(lo == cursor, 'Contiguous complete nonoverlapping header')
        cursor = hi
    require(8 + size + cursor == path.stat().st_size, 'Exact complete file extent')
    return doc, 8 + size


def main():
    os.sched_setaffinity(0, {45})
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    signal.alarm(90)
    started = time.monotonic()
    ap_path = H / (CAP + 'admitted-plan-v2.json')
    ap = load(ap_path)
    job, launch, closed = (load(JOB / n) for n in ('job.json', 'launch.json', 'receipt.json'))
    child_launch, child, result = (load(CONTROL / n) for n in ('launch.json', 'receipt.json', 'result.json'))
    summary = load(JOB / 'worker/result.json')
    require(closed['exit_code'] == child['exit_code'] == 0 and not closed['timed_out'], 'Actual closed C0 capture')
    require(closed['label'] == ap['job_label'] == job['label'] and ap['endpoint_updates'] == {'control': 1}, 'Exact control-only job')
    require(launch['command'] == closed['command'] and child_launch['command'] == child['command'], 'Exact launch/receipt commands')
    require(child['plan_SHA256'] == EVIDENCE[str(ap_path)] == child_launch['outer_plan_sha256'], 'Actual AP binding')
    require(launch['job_sha256'] == EVIDENCE[str(JOB / 'job.json')], 'Actual manifest binding')
    require(launch['gpus'] == closed['gpus'] == job['gpus'] == list(range(6)), 'Original six GPU allocation')
    require(launch['uuids'] == child_launch['uuids'] == result['uuids'] == ap['GPU_UUIDs'], 'Physical GPU identity')
    require(datetime.fromisoformat(launch['started_utc']) <= datetime.fromisoformat(child['started_utc'])
            < datetime.fromisoformat(child['finished_utc']) <= datetime.fromisoformat(closed['finished_utc']), 'Real clock containment')
    require(summary['order'] == ['control'] and not summary['raw_resident_candidate_in_this_job'], 'Control-only truthful summary')
    require(load(JOB / 'worker/executed-plan.json') == ap, 'Executed protected AP')
    registry = job['source_sha256']
    require(len(ap['source_sha256']) == 263 and registry == {**ap['source_sha256'], str(ap_path): EVIDENCE[str(ap_path)]}
            and registry == launch['source_sha256'], 'All263 protected pins plus AP launch join')
    for path, expected in registry.items():
        require(digest(path) == expected and (JOB / 'sources' / expected).is_file(), 'Fresh live source and archived pin presence')
    qualified = load(ap['current_qualified_control']['path'])
    require(EVIDENCE[ap['current_qualified_control']['path']] == ap['current_qualified_control']['sha256']
            and qualified['performance_qualified'], 'Exact existing qualified grouped control')
    old = load(Path(qualified['arms']['candidate']['worker']) / 'result.json')
    names = old['per_rank'][0]['parameter_names']
    require(len(names) == len(set(names)) == 220, 'Original220 named adapters')
    scope = result['measurement_scope']
    require(scope['state_protocol'] == qualified['original_protocol']['scope']['state_protocol']
            and scope['measured_batch_indices'] == [0] and scope['warmup_batch_index'] == 0
            and scope['batch_sha256'] == qualified['original_protocol']['scope']['batch_sha256'], 'Original reset and batch schedule')
    require(result['activation_storage'] == 'cpu' and result['world_size'] == 6 and result['diagnostic_timing']
            and result['source_sha256'] == ap['selected_worker_sha256'], 'Current qualified native workload')
    rank_proofs = []
    for rank in range(6):
        r = result['per_rank'][rank]
        require(r['rank'] == rank and r['parameter_names'] == names
                and r['initial_adapter_sha256'] == old['per_rank'][rank]['initial_adapter_sha256'], 'Initial220 per-rank exact digest and order')
        rows = load(CONTROL / f'rank{rank}.json')['rows']
        require(rows == r['rows'] and len(rows) == 2, 'Warmup plus one productive update')
        for repetition, row in enumerate(rows):
            require(row['repetition'] == repetition and row['warmup'] == (repetition == 0)
                    and row['optimizer_step'] == 1 and row['batch_index'] == 0
                    and row['batch_sha256'] == scope['batch_sha256'][0]
                    and row['global_target_tokens'] == 417 and math.isfinite(row['global_loss_contribution'])
                    and math.isfinite(row['adapter_grad_norm']), 'Original finite warmup/reset/Adam1 contract')
        pack = load(CONTROL / f'packed-retention-rank{rank}.json')
        start = load(CONTROL / f'lease-startup-rank{rank}.json')
        boot = load(CONTROL / f'rank{rank}.boot.json')
        require(pack['completed'] and pack['mode'] == start['mode'] == 'control' and pack['rank'] == start['rank'] == rank
                and pack['source_sha256'] == ap['source_sha256'] and pack['plan_sha256'] == start['plan_sha256'] == EVIDENCE[str(ap_path)]
                and pack['entry_sha256'] == start['entry_sha256'] == ap['source_sha256'][str(H / (CAP + 'entry-v2.py'))]
                and pack['original_native_methods_restored'], 'Actual per-rank source/cleanup binding')
        witness = pack['queue_ancestor_lease_witness']
        require(witness == start['queue_ancestor_lease_witness'] and witness['source_closure_exact']
                and witness['launch_PID'] == child_launch['pid'] and witness['rank_PID'] == boot['pid'] == start['rank_PID']
                and witness['boot_id'] == launch['boot_id'] == child_launch['boot_id']
                and witness['outer_launch_sha256'] == EVIDENCE[str(JOB / 'launch.json')]
                and witness['outer_job_sha256'] == EVIDENCE[str(JOB / 'job.json')]
                and witness['inner_launch_sha256'] == EVIDENCE[str(CONTROL / 'launch.json')]
                and witness['conflict_probes_blocked'] == 7 and not witness['duplicate_lease_acquisition'], 'Closed actual ancestor leases')
        desc = witness['lease_descriptors']
        expected_locks = {str(ROOT / 'grpo_workstation_lab/orchestration/lease.lock')}
        expected_locks |= {str(ROOT / f'grpo_workstation_lab/orchestration/gpu-leases/{uuid}.lock') for uuid in ap['GPU_UUIDs']}
        require(set(desc) == expected_locks and all(v['mode'] == ('READ' if p.endswith('/lease.lock') else 'WRITE')
                and 'FLOCK' in v['lock'] for p, v in desc.items()), 'All exclusive physical leases plus shared orchestration lock')
        cleanup = load(CONTROL / f'diagnostic-hook-cleanup-rank{rank}.json')
        require(cleanup['completed_original_update_export'] and cleanup['all_observers_restored']
                and not cleanup['cleanup_errors'] and len(cleanup['observers']) == 2
                and all(o['observer_restored'] for o in cleanup['observers']), 'Both actual observers restored')
        route = load(CONTROL / f'raw-resident-route-rank{rank}.json')['stats']
        require(route['methods_restored'] and route['owned_cache_empty_after_close']
                and route['maximum_entries'] == 240 and route['immutable_versions_unchanged'], 'Original240 CPU layout lifecycle')
        grouped = load(CONTROL / f'raw-original6-grouped-binding-rank{rank}.json')
        require(grouped['stats']['MLP_methods_restored'] and grouped['stats']['reuse']['methods_restored']
                and grouped['stats']['reuse']['retained_cache_empty_after_close'], 'Grouped sibling lifecycle')
        state = load(CONTROL / f'rank{rank}.training-state.json')
        head, base = header(CONTROL / f'rank{rank}.training-state.safetensors')
        require(state['parameter_names'] == names and len(state['tensors']) == len(head) == 880
                and state['rank'] == rank and state['world_size'] == 6, 'Complete local220/880 state geometry')
        keys = {f'parameter_{i}' for i in range(220)} | {f'optimizer_{i}_{k}' for i in range(220) for k in ('step', 'exp_avg', 'exp_avg_sq')}
        require(set(head) == set(state['tensors']) == keys, 'Complete named state coverage')
        with (CONTROL / f'rank{rank}.training-state.safetensors').open('rb') as stream:
            for i, name in enumerate(names):
                parameter = state['tensors'][f'parameter_{i}']
                for key in (f'parameter_{i}', f'optimizer_{i}_exp_avg', f'optimizer_{i}_exp_avg_sq'):
                    meta = state['tensors'][key]
                    require(meta['parameter_name'] == name and meta['local_shape'] == parameter['local_shape']
                            and meta['global_shape'] == parameter['global_shape'] and meta['dtype'] == 'torch.bfloat16'
                            and meta['distributed'] and meta['placements'] == ['S(0)'] and meta['mesh_ranks'] == list(range(6))
                            and meta['mesh_coordinate'] == [rank] and head[key]['shape'] == meta['local_shape']
                            and head[key]['dtype'] == 'BF16', 'Actual local distributed shape/dtype/mesh')
                g = parameter['global_shape']; chunk = (g[0] + 5) // 6
                require(parameter['local_shape'] == [max(0, min(chunk, g[0] - rank * chunk)), *g[1:]], 'Original dim0 shard geometry')
                key = f'optimizer_{i}_step'
                require(head[key]['dtype'] == 'F32' and head[key]['shape'] == [], 'Only F32 scalar Adam step')
                stream.seek(base + head[key]['data_offsets'][0]); value = stream.read(4)
                COUNTS['Adam_step_payload_bytes'] += len(value)
                require(len(value) == 4 and struct.unpack('<f', value)[0] == 1.0, 'Actual Adam step1 scalar')
        rank_proofs.append({'rank': rank, 'initial_adapter_sha256': r['initial_adapter_sha256'], 'adapter_count': 220,
                            'local_state_tensor_count': 880, 'actual_Adam_step_scalars': 220, 'all_steps': 1,
                            'source_lease_cleanup_joined': True})
    require(COUNTS['Adam_step_payload_bytes'] == 5280, 'Exact allowed Adam scalar payload budget')
    full, _ = header(CONTROL / 'adapters.full.safetensors')
    require(set(full) == set(names) and all(v['dtype'] == 'BF16' for v in full.values()), 'Full220 adapter header')
    fixtures = {}
    for kind, width, kv, layer in [('local', 256, 16, 1), ('global', 512, 4, 5)]:
        meta_path = CONTROL / f'native-attention-fixtures/{kind}.json'
        m = load(meta_path)
        require(m['completed'] and m['kind'] == kind and m['mode'] == 'control' and m['rank'] == 1 and m['layer'] == layer
                and m['source_repetition'] == 1 and m['source_batch_index'] == 0 and m['global_target_tokens'] == 417
                and m['initial_adapter_sha256'] == result['per_rank'][1]['initial_adapter_sha256']
                and m['batch_sha256'] == scope['batch_sha256'][0], 'Actual source fixture initial/batch/update join')
        require(m['source_sha256'] == ap['source_sha256'][m['source']] and m['scaling'] == 1.0 and m['dropout'] == 0.0
                and m['module_is_causal'] and m['mask_type'] == 'TrainingMask' and m['mask_length'] == 1924
                and m['mask_window'] == m['window'] == (1024 if kind == 'local' else None) and m['groups'] == 32 // kv,
                'Actual native mask/GQA/scalars')
        require(m['other_caller_arguments'] == {'position_ids': {'type': 'Tensor'}}, 'Exact observed extra caller argument')
        head, _ = header(m['payload']['path'])
        require(set(head) == set(m['tensors']) == {'Q', 'K', 'V', 'Y', 'gO', 'gQ', 'gK', 'gV'}
                and Path(m['payload']['path']).stat().st_size == m['payload']['bytes'], 'Eight fixture tensors complete header/extent')
        for name, v in m['tensors'].items():
            shape = [1, 1924, 32, width] if name in ('Y', 'gO') else [1, 32 if name in ('Q', 'gQ') else kv, 1924, width]
            require(v['shape'] == shape and head[name]['shape'] == shape and head[name]['dtype'] == 'BF16'
                    and v['dtype'] == 'torch.bfloat16' and v['original_device'] == 'cuda:1'
                    and len(v['represented_sha256']) == 64, 'Represented native geometry/dtype/digest declaration')
            span = 1
            for stride, size in sorted(zip(v['stride'], shape)):
                if size > 1:
                    require(stride >= span, 'Nonoverlapping positive recorded strides')
                    span = stride * (size - 1) + span
        fixtures[kind] = {'metadata': {'path': str(meta_path), 'sha256': EVIDENCE[str(meta_path)]},
                          'payload': m['payload'], 'tensor_count': 8, 'source_initial_batch_scalars_strides_joined': True,
                          'finite_scope': 'Pinned capture retain requires finite for every tensor under no_grad; no independent payload scan here.',
                          'payload_hash_independently_verified_here': False}
    source_proof = load(H / (CAP + 'source-proof-result-v2.json'))
    require(source_proof['capture_after_reset_zero_digest_before_forward'] and source_proof['original_backward_clip_Adam_FSDP_math_storage_unchanged'], 'Exact reset/callback source proof')
    native_dir = ROOT / 'grpo_workstation_lab/adapters'
    v6 = (native_dir / 'gemma_tiled_efficient_training_v6.py').read_text()
    forward = next(n for n in ast.walk(ast.parse(v6)) if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    uses = [n for n in ast.walk(forward) if isinstance(n, ast.Name) and n.id == 'kwargs' and isinstance(n.ctx, ast.Load)]
    calls = [n for n in ast.walk(forward) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == 'kwargs']
    require(len(uses) == len(calls) == 1 and calls[0].func.attr == 'get'
            and ast.literal_eval(calls[0].args[0]) == 'output_attentions', 'Pinned forward kwargs def-use: position_ids not consumed')
    operation = load(H / (PREFIX + 'operation-preparation-v2.json'))
    out = {'schema': 'actual_native_control_capture_provenance_review_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
           'status': 'PASS_PROVENANCE_HELD_FROZEN_OPERATION_V2_EXTRA_CALLER_ARGUMENT', 'capture_provenance_passed': True,
           'operation_v2_admission_ready': False, 'root_capture_review_eligible': True,
           'actual_job': str(JOB), 'outer_closed_utc': closed['finished_utc'], 'child_closed_utc': child['finished_utc'],
           'source_closure': {'protected_source_pins': 263, 'manifest_pins_including_AP': 264,
                              'fresh_live_SHA_all_pass': True, 'archived_pin_files_present': True,
                              'archive_bytes_not_reread': True, 'launch_and_all_six_rank_registry_match': True},
           'rank_proofs': rank_proofs, 'fixtures': fixtures,
           'known_native_baseline': {'path': ap['current_qualified_control']['path'], 'sha256': ap['current_qualified_control']['sha256'],
                                     'scope': 'Existing scoped grouped/CPU-layout qualification; new capture diagnostic only, no fresh quality claim.'},
           'position_ids_source_join': {'observed': {'position_ids': {'type': 'Tensor'}},
                                       'native_v8_SHA256': ap['source_sha256'][str(native_dir / 'gemma_tiled_efficient_training_v8.py')],
                                       'native_v6_SHA256': ap['source_sha256'][str(native_dir / 'gemma_tiled_efficient_training_v6.py')],
                                       'v6_kwargs_loads': 1, 'only_key_read': 'output_attentions',
                                       'conclusion': 'Ignored after represented post-norm/rotary QKV boundary; retain metadata. Exact allowlist successor needed.'},
           'operation_v2_blocker': 'admission requires not meta[other_caller_arguments]; both actual captures record ignored position_ids Tensor.',
           'operation_preparation_SHA256': EVIDENCE[str(H / (PREFIX + 'operation-preparation-v2.json'))],
           'remaining_operation_gates': ['Root source review and actual immutable successor AP admission call',
                                        'Bounded operation full attention payload hashes and represented tensor byte/finite validation',
                                        'Original/candidate repeats and independent FP32 numerical screens'],
           'qualifications': {'numerical': False, 'pilot': False, 'broader_quality': False, 'performance_promotion': False,
                              'physics_limit': False, 'whole_training_or_sustained_claim': False},
           'limits': {'CPU': 45, 'math_threads': 1, 'AS_bytes': 2**30, 'seconds': 90, 'allowed_Adam_scalar_bytes': 5280},
           'receipt': {'exit_code': 0, 'seconds': time.monotonic() - started, 'RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                       'CPU_affinity': sorted(os.sched_getaffinity(0)), 'framework_imports': 0, 'GPU_calls': 0, 'bytes': COUNTS},
           'evidence_SHA256': EVIDENCE}
    output = H / (PREFIX + 'actual-capture-provenance-v1.json')
    output.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'status': out['status'], 'path': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'receipt': out['receipt']}))


if __name__ == '__main__':
    main()
