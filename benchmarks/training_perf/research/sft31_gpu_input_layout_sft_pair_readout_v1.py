"""Offline matched31B layout pair: source, cache, time/energy and named-state diagnostics."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import threading
import time

RESEARCH = Path(__file__).resolve().parent
ROOT = RESEARCH.parents[2]
ENTRY = RESEARCH / 'sft31_gpu_input_layout_sft_entry_v1.py'
PLAN = RESEARCH / 'sft31-gpu-input-layout-sft-v1-plan.json'
SFT = ROOT / 'benchmarks/training_perf/sft.py'
NATIVE = ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
PHASES = ('forward_seconds', 'backward_seconds', 'gradient_validation_clip_seconds',
          'optimizer_seconds', 'final_sync_wait_seconds')
LIMIT = 306561024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def change(a, b):
    return 100 * (b / a - 1) if a is not None and a > 0 and b is not None else None


def validate_cache(cache, mode, rank):
    require(not cache['CPU_prepared_mirror_enabled'] and cache['no_CPU_mirror_device_index'] == rank,
            'Original gpu_only one-device guard')
    require(all(cache[k] == 0 for k in ('CPU_prepared_bytes', 'CPU_peak_prepared_bytes', 'CPU_projection_entries')),
            'No prepared CPU mirror')
    require(cache['CPU_limit_bytes'] == cache['GPU_layer_limit_bytes'] == LIMIT
        and 0 < cache['GPU_peak_layer_bytes'] <= LIMIT
        and cache['CPU_input_layout_cache_enabled'], 'Original bounded prepared/host mode')
    require(set(cache['GPU_active_layers']) <= {str(rank)}, 'Mixed rank CUDA devices')
    stage = cache['input_layout_stage_observation']
    require(stage['mode'] == mode and stage['staged_layers'] == list(range(60))
        and stage['staging_calls'] == cache['native_repack_calls'], 'All60 actual staging/native preparation coverage')
    device = 'cpu' if mode == 'cpu' else 'cuda'
    require(stage['last_returned_types'] == [['torch.int32', device], ['torch.bfloat16', device]],
            'Actual returned packed/scales end types')
    if mode == 'cpu':
        require(stage['rowmajor_cache'] is None and 0 < cache['CPU_input_layout_bytes']
            <= cache['CPU_input_peak_layout_bytes'] <= LIMIT
            and cache['CPU_input_layout_hits'] + cache['CPU_input_layout_misses'] == stage['staging_calls'],
            'Original host transposed cache ledger')
    else:
        require(all(cache[k] == 0 for k in ('CPU_input_layout_bytes', 'CPU_input_peak_layout_bytes',
            'CPU_input_layout_hits', 'CPU_input_layout_misses', 'CPU_input_layer_evictions', 'CPU_input_layout_entries'))
            and cache['CPU_input_layout_layer'] is None, 'Candidate original host-layout counters intentionally zero')
        row = stage['rowmajor_cache']
        require(not row['cache_contains_CUDA_tensors'] and row['device_index'] == rank
            and row['host_limit_bytes'] == LIMIT and 0 < row['host_rowmajor_bytes']
            <= row['host_rowmajor_peak_bytes'] <= LIMIT and row['current_layer'] in range(60),
            'Candidate separate CPU-only row cache/device/layer bound')
        require(row['GPU_layout_calls'] == stage['staging_calls']
            == row['host_rowmajor_hits'] + row['host_rowmajor_misses']
            and row['logical_uploaded_bytes'] > 0 and row['logical_group_input_bytes'] > 0,
            'Candidate original-stem / ordered-group logical staging counts')
    return stage


def completed(job, mode):
    result, manifest, launch, receipt = [read(job / path) for path in
        ('worker/result.json', 'job.json', 'launch.json', 'receipt.json')]
    require(receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['reason'] == 'completed'
        and 'resource_violation' not in receipt, 'Both queue lifetimes must finish cleanly')
    require(manifest['kind'] == 'performance' and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6))
        and manifest['layout_mode'] == mode, 'Actual exclusive six-GPU declared arm')
    require(manifest['cpu_threads'] == 26 and manifest['worker_threads'] == 4
        and manifest['max_ram_gib'] == 209 and manifest['timeout_seconds'] == 600, 'Bounded pair resources')
    require(launch['source_sha256'] == manifest['source_sha256'], 'Admitted/launch source identities')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Archived source bytes changed')
    plan = read(job / 'sources' / manifest['source_sha256'][str(PLAN)])
    require(manifest['max_gpu_memory_mib'] == plan['cost']['max_added_GPU_memory_MiB'], 'Declared original added-NVML caps')
    require(all(manifest['source_sha256'][path] == digest for path, digest in plan['source_sha256'].items()),
            'Actual source closure versus preparation')
    require(launch['command'] == receipt['command']
        == [part.replace('{output}', str(job / 'worker')) for part in manifest['command']], 'Actual wrapper argv')
    require(result['uuids'] == launch['uuids'] == plan['uuids'] and result['model'] == '31b'
        and result['world_size'] == 6 and result['lora_rank'] == 32 and result['lora_alpha'] == 64
        and result['source_sha256'] == manifest['source_sha256'][str(SFT)], 'Original worker/hardware/model identity')
    require(result['trajectory'] and not result['full_adapter_export'] and not result['diagnostic_timing']
        and 'heldout_quality' not in result and result['profiled_repetition'] is None
        and len(result['aggregate']) == 1 and len(result['per_rank']) == 6, 'One original unprofiled prefix update')
    for key, value in [('attention', 'eager'), ('softmax', 'torch'), ('activation_storage', 'cpu'),
                       ('checkpoint_cache', 'none'), ('native_prepared_cache', 'gpu_only'),
                       ('native_host_input_cache', 'layer'), ('assignment', 'original')]:
        require(result[key] == value, 'Original SFT math/cache contract: ' + key)
    require(result['checkpoint_bytes'] == plan['checkpoint_identity']['bytes']
        and result['checkpoint_header_sha256'] == plan['checkpoint_identity']['header_sha256']
        and result['measurement_scope']['measured_batch_indices'] == [0], 'Admitted checkpoint/batch0 prefix')
    require(not list((job / 'worker').glob('quality.json'))
        and not list((job / 'worker').glob('adapters.full.safetensors')), 'No additional heldout/full adapter evaluation')
    for rank, report in enumerate(result['per_rank']):
        require(report['rank'] == rank and len(report['rows']) == 2, 'Actual rank/update coverage')
        admission = read(job / f'worker/gpu-layout-entry-rank{rank}.json')
        end = read(job / f'worker/gpu-layout-completed-rank{rank}.json')
        require(admission['rank'] == end['rank'] == rank and admission['mode'] == end['mode'] == mode
            and admission['entry_sha256'] == end['entry_sha256'] == manifest['source_sha256'][str(ENTRY)]
            and admission['plan_sha256'] == manifest['source_sha256'][str(PLAN)]
            and admission['source_sha256'] == plan['source_sha256'], 'Executed isolated entry/plan closure')
        require(admission['canonical_native'] == 'qat_actor_native_marlin_linear_v4'
            and admission['executed_native_path'] == str(NATIVE), 'Original canonical native source execution')
        require(admission['selected_before_native_use'] and admission['factory_selector_alias_exact']
            and admission['norm_GPU_clear_alias_exact'] and end['NCCL_destroyed']
            and end['all60_layers_staged'] and end['full_clear_complete'], 'Actual admission/aliases/all60/NCCL/fullclear')
        require(admission['cache_at_admission']['native_forward_calls'] == 0, 'Before first native use')
        clear = end['after_full_clear']
        require(all(clear[k] == 0 for k in ('CPU_prepared_bytes', 'GPU_current_layer_bytes', 'CPU_input_layout_bytes',
            'CPU_projection_entries', 'GPU_projection_entries', 'CPU_input_layout_entries')), 'Original caches emptied')
        if mode == 'gpu':
            row = clear['input_layout_stage_observation']['rowmajor_cache']
            require(row['host_rowmajor_bytes'] == row['host_stem_entries'] == 0 and row['current_layer'] is None,
                    'Candidate row cache explicitly released')
        for rep, row in enumerate(report['rows']):
            require(row['repetition'] == rep and row['warmup'] == (rep == 0) and not row['profiled']
                and row['optimizer_step'] == 1 and row['batch_index'] == 0
                and row['batch_sha256'] == plan['contract']['batch0_sha256']
                and row['global_input_tokens'] == 9581 and row['global_target_tokens'] == 417,
                'Original warmup/reset batch0/step1 contract')
            require(math.isfinite(row['global_loss_contribution']) and math.isfinite(row['adapter_grad_norm'])
                and row['adapter_grad_norm'] > 0 and row['nonzero_lora_a_gradient_count'] == 0,
                'Original finite gradient/zero-A first-update diagnostics')
            require(all(math.isfinite(row[k]) and row[k] >= 0 for k in PHASES)
                and close(sum(row[k] for k in PHASES), row['step_seconds']), 'Actual phase sum')
            validate_cache(row['native_prepared_cache_observation'], mode, rank)
    rows, aggregate = [r['rows'][1] for r in result['per_rank']], result['aggregate'][0]
    require(close(aggregate['step_seconds'], max(r['step_seconds'] for r in rows))
        and close(aggregate['loss'], sum(r['global_loss_contribution'] for r in rows))
        and aggregate['batch_index'] == 0 and aggregate['input_tokens'] == 9581
        and aggregate['target_tokens'] == 417, 'Actual aggregate update')
    require(close(aggregate['input_tokens_per_second'], 9581 / aggregate['step_seconds']), 'Input token rate')
    for energy, expected in [(aggregate['joules'], [r['energy']['joules'] for r in rows]),
        (result['measured_loop']['joules'], [r['measured_loop_energy']['joules'] for r in result['per_rank']])]:
        require((energy is None) == any(v is None for v in expected), 'Missing board counters remain null')
        if energy is not None:
            require(all(math.isfinite(v) and v >= 0 for v in expected) and close(energy, sum(expected)), 'Raw board energy sum')
    require(result['measured_loop']['updates'] == 1
        and close(result['measured_loop']['seconds'], max(r['measured_loop_energy']['seconds'] for r in result['per_rank']))
        and close(result['measured_loop']['input_tokens_per_second'], 9581 / result['measured_loop']['seconds']), 'Measured-loop denominator')
    return result, manifest, launch


def header(path):
    with path.open('rb') as file:
        size = int.from_bytes(file.read(8), 'little')
        require(0 < size <= 8 * 1024**2, 'Bounded retained tensor header')
        values = json.loads(file.read(size))
    values.pop('__metadata__', None)
    widths = {'BF16': 2, 'F32': 4, 'F64': 8}
    intervals = []
    for key, item in values.items():
        start, end = item['data_offsets']
        require(item['dtype'] in widths and end - start == math.prod(item['shape']) * widths[item['dtype']],
                'Retained floating dtype/shape extent: ' + key)
        intervals.append((start, end))
    previous = 0
    for start, end in sorted(intervals):
        require(start == previous and end >= start, 'Complete nonoverlapping tensor payload')
        previous = end
    require(previous == path.stat().st_size - size - 8, 'Exact tensor payload/file length')
    return size + 8, values


def arrays(a, b, names, np, *, gradient=False):
    oa, ha = header(a)
    ob, hb = header(b)
    require(ha == hb and set(ha) == set(names), 'Same retained named tensor representation')
    reports, digests = [], [hashlib.sha256(), hashlib.sha256()]
    for key, name in names.items():
        item = ha[key]
        count = math.prod(item['shape'])
        dtype = {'BF16': '<u2', 'F32': '<f4', 'F64': '<f8'}[item['dtype']]
        xmap = np.memmap(a, mode='r', dtype=dtype, offset=oa + item['data_offsets'][0], shape=(count,))
        ymap = np.memmap(b, mode='r', dtype=dtype, offset=ob + item['data_offsets'][0], shape=(count,))
        aa = bb = ee = dot = 0.
        numeric_diff = byte_diff = xnonzero = ynonzero = 0
        maxabs = 0.
        scalar_values = None
        try:
            for first in range(0, count, 1 << 18):
                xr, yr = xmap[first:first + (1 << 18)], ymap[first:first + (1 << 18)]
                digests[0].update(memoryview(xr))
                digests[1].update(memoryview(yr))
                byte_diff += int(np.count_nonzero(xr.view(np.uint8) != yr.view(np.uint8)))
                if item['dtype'] == 'BF16':
                    x = (xr.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                    y = (yr.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                else:
                    x, y = xr.astype(np.float64), yr.astype(np.float64)
                require(np.isfinite(x).all() and np.isfinite(y).all(), 'Finite retained tensor: ' + name)
                d = y - x
                if count == 1:
                    scalar_values = [float(x[0]), float(y[0])]
                numeric_diff += int(np.count_nonzero(d))
                xnonzero += int(np.count_nonzero(x))
                ynonzero += int(np.count_nonzero(y))
                aa += float(np.sum(x * x)); bb += float(np.sum(y * y))
                ee += float(np.sum(d * d)); dot += float(np.sum(x * y))
                maxabs = max(maxabs, float(np.max(np.abs(d))) if len(d) else 0.)
        finally:
            # Drop exported views before closing the small file mappings.
            del xr, yr, x, y, d
            xmap._mmap.close(); ymap._mmap.close()
        if gradient and 'lora_A' in name:
            require(xnonzero == ynonzero == 0, 'First-reset zero-B raw LoRA_A gradient')
        rms = math.sqrt(aa / count) if count else 0.
        reports.append({'key': key, 'name': name, 'dtype': item['dtype'], 'shape': item['shape'],
            'elements': count, 'all_finite': True, 'nonzero_elements': [xnonzero, ynonzero],
            'byte_exact': byte_diff == 0, 'unequal_bytes': byte_diff, 'unequal_values': numeric_diff,
            'scalar_values': scalar_values,
            'reference_square_sum': aa, 'candidate_square_sum': bb, 'error_square_sum': ee,
            'relative_l2': math.sqrt(ee / aa) if aa else (0. if not ee else None),
            'cosine': dot / math.sqrt(aa * bb) if aa and bb else (1. if not aa and not bb else None),
            'max_abs_error': maxabs, 'error_RMS': math.sqrt(ee / count) if count else 0.,
            'reference_RMS': rms, 'max_abs_error_over_reference_RMS': maxabs / rms if rms else (0. if not maxabs else None)})
    norm, error = sum(r['reference_square_sum'] for r in reports), sum(r['error_square_sum'] for r in reports)
    return {'all_byte_exact': all(r['byte_exact'] for r in reports),
        'combined_relative_l2': math.sqrt(error / norm) if norm else (0. if not error else None),
        'raw_ordered_tensor_sha256': [h.hexdigest() for h in digests], 'named_tensors': reports}


def compare(control_job, candidate_job):
    control, cj, cl = completed(control_job, 'cpu')
    candidate, bj, bl = completed(candidate_job, 'gpu')
    require(cj['source_sha256'] == bj['source_sha256'], 'Fresh source-identical wrapper pair')
    for key in ('boot_id', 'loaded_driver', 'uuids', 'environment', 'cores'):
        require(cl[key] == bl[key], 'Same admitted runtime: ' + key)
    require(cj['command'][:-3] == bj['command'][:-3], 'Only selected layout mode differs')
    for key in ('inputs_sha256', 'source_sha256', 'model_config_sha256', 'checkpoint_header_sha256',
                'checkpoint_bytes', 'example_order', 'lora_rank', 'lora_alpha', 'torch', 'transformers',
                'measurement_scope', 'input_helper_sha256'):
        require(control[key] == candidate[key], 'Same SFT cohort: ' + key)
    # Array imports and reads happen only after BOTH complete/source/cache checks.
    import numpy as np
    ranks, all_gradients, all_states = [], [], []
    for rank, (a, b) in enumerate(zip(control['per_rank'], candidate['per_rank'])):
        require(a['initial_adapter_sha256'] == b['initial_adapter_sha256'] and a['parameter_names'] == b['parameter_names'],
                'Common initial adapters and named parameter ordering')
        names = {f'parameter_{i}': name for i, name in enumerate(a['parameter_names'])}
        aw, bw = control_job / 'worker', candidate_job / 'worker'
        gradients = arrays(aw / f'rank{rank}.gradients.safetensors', bw / f'rank{rank}.gradients.safetensors', names, np, gradient=True)
        rows = [a['rows'][1], b['rows'][1]]
        require(gradients['raw_ordered_tensor_sha256'] == [r['gradient_sha256'] for r in rows], 'Actual preclip array hashes')
        metas = [read(w / f'rank{rank}.training-state.json') for w in (aw, bw)]
        require(metas[0] == metas[1] and metas[0]['format'] == 'sft_local_adapter_adam_state_v1'
            and metas[0]['rank'] == rank and metas[0]['world_size'] == 6
            and metas[0]['parameter_names'] == a['parameter_names'] and metas[0]['full_adapter_file'] is None,
            'Original implicit local-state metadata/DTensor layout')
        expected_keys = set(names) | {f'optimizer_{i}_{kind}' for i in range(len(names))
                                     for kind in ('step', 'exp_avg', 'exp_avg_sq')}
        require(set(metas[0]['tensors']) == expected_keys and len(names) == 220,
                'All220 original adapters and660 AdamW tensors are retained')
        state_names = {k: v['parameter_name'] + ('.AdamW.' + v['optimizer_key'] if 'optimizer_key' in v else '')
                       for k, v in metas[0]['tensors'].items()}
        state = arrays(aw / f'rank{rank}.training-state.safetensors', bw / f'rank{rank}.training-state.safetensors', state_names, np)
        for tensor in state['named_tensors']:
            record = metas[0]['tensors'][tensor['key']]
            require(record['local_shape'] == tensor['shape']
                and record['dtype'] == {'BF16': 'torch.bfloat16', 'F32': 'torch.float32', 'F64': 'torch.float64'}[tensor['dtype']],
                'Exported local state shape/dtype')
            if record['distributed']:
                require(record['placements'] == ['S(0)'] and record['mesh_ranks'] == list(range(6))
                    and record['mesh_coordinate'] == [rank], 'Retained rank-local DTensor mesh geometry')
            if record.get('optimizer_key') == 'step':
                require(tensor['elements'] == 1 and tensor['scalar_values'] == [1., 1.], 'Actual retained AdamW +1 step')
        counters = []
        for report in (a, b):
            before, after = [r['native_prepared_cache_observation'] for r in report['rows']]
            native = {k: after[k] - before[k] for k in ('native_forward_calls', 'native_repack_calls', 'GPU_layer_transitions',
                'CPU_input_layout_hits', 'CPU_input_layout_misses', 'CPU_input_layer_evictions')}
            stages = [c['input_layout_stage_observation'] for c in (before, after)]
            row = {k: stages[1]['rowmajor_cache'][k] - stages[0]['rowmajor_cache'][k]
                   for k in ('host_rowmajor_hits', 'host_rowmajor_misses', 'host_rowmajor_evictions',
                             'logical_uploaded_bytes', 'logical_group_input_bytes', 'GPU_layout_calls')} if stages[1]['rowmajor_cache'] else None
            counters.append({'original_native_count_delta': native, 'rowmajor_delta': row,
                'warmup_cache': before, 'measured_update_cache': after})
        require(counters[0]['original_native_count_delta']['native_forward_calls']
            == counters[1]['original_native_count_delta']['native_forward_calls']
            and counters[0]['original_native_count_delta']['native_repack_calls']
            == counters[1]['original_native_count_delta']['native_repack_calls'], 'Same native computation/preparation request count')
        ranks.append({'physical_gpu': rank, 'UUID': control['uuids'][rank], 'initial_adapters_exact': True,
            'control_row': rows[0], 'candidate_row': rows[1], 'loss_difference': rows[1]['global_loss_contribution'] - rows[0]['global_loss_contribution'],
            'phase_change_pct': {k: change(rows[0][k], rows[1][k]) for k in PHASES},
            'step_change_pct': change(rows[0]['step_seconds'], rows[1]['step_seconds']),
            'board_energy_change_pct': change(rows[0]['energy']['joules'], rows[1]['energy']['joules']),
            'peak_allocated_bytes': [r['peak_allocated_bytes'] for r in rows],
            'peak_reserved_bytes': [r['peak_reserved_bytes'] for r in rows],
            'cache_ledgers': counters, 'gradient_diagnostics': gradients, 'state_diagnostics': state})
        all_gradients.extend(dict(t, physical_gpu=rank) for t in gradients['named_tensors'])
        all_states.extend(dict(t, physical_gpu=rank) for t in state['named_tensors'])
    aa, bb = control['aggregate'][0], candidate['aggregate'][0]
    loss_error = abs(bb['loss'] - aa['loss'])
    largest = sorted(all_gradients, key=lambda t: t['relative_l2'] if t['relative_l2'] is not None else math.inf, reverse=True)[:20]
    files = [Path(__file__), PLAN]
    for job in (control_job, candidate_job):
        files.extend(job / name for name in ('receipt.json', 'job.json', 'launch.json', 'log.txt'))
        files.extend(sorted((job / 'worker').glob('*.json')))
        files.extend(sorted((job / 'worker').glob('*.safetensors')))
    return {'schema': 'sft31_gpu_input_layout_SFT_matched_pair_readout_v1', 'status': 'completed_matched_prefix_pair',
        'control_job': str(control_job), 'candidate_job': str(candidate_job),
        'scope': 'One warmup + one restored batch0 fixture-prefix update; no actual data change, no later nonzero-A gradient, no heldout quality; original implicit local-state exports outside timing.',
        'source_identical_fresh_pair': True, 'all60_layers_staged_and_caches_released': True,
        'executed_source_identity': {'original_SFT_sha256': cj['source_sha256'][str(SFT)],
            'original_native_sha256': cj['source_sha256'][str(NATIVE)],
            'common_entry_sha256': cj['source_sha256'][str(ENTRY)],
            'control_layout_handler_sha256': None,
            'candidate_layout_handler_sha256': bj['source_sha256'][str(RESEARCH / 'sft31_gpu_input_layout_v1.py')],
            'scope': 'Same archived source bundle; CPU arm executes original native layout, GPU arm additionally selects the pinned row-major layout handler before native use.'},
        'control_aggregate': aa, 'candidate_aggregate': bb,
        'control_measured_loop': control['measured_loop'], 'candidate_measured_loop': candidate['measured_loop'],
        'step_time_change_pct': change(aa['step_seconds'], bb['step_seconds']),
        'step_throughput_change_pct': change(aa['input_tokens_per_second'], bb['input_tokens_per_second']),
        'loop_throughput_change_pct': change(control['measured_loop']['input_tokens_per_second'], candidate['measured_loop']['input_tokens_per_second']),
        'step_board_energy_change_pct': change(aa['joules'], bb['joules']),
        'loop_board_energy_change_pct': change(control['measured_loop']['joules'], candidate['measured_loop']['joules']),
        'loss_absolute_difference': loss_error,
        'all_named_gradient_bytes_exact': all(t['byte_exact'] for t in all_gradients),
        'all_local_adapter_AdamW_state_bytes_exact': all(t['byte_exact'] for t in all_states),
        'maximum_named_gradient_relative_l2': max((t['relative_l2'] for t in all_gradients if t['relative_l2'] is not None), default=None),
        'largest_named_gradient_relative_l2_differences': largest,
        'largest_named_gradient_max_abs_over_RMS': sorted(all_gradients, key=lambda t: t['max_abs_error_over_reference_RMS']
            if t['max_abs_error_over_reference_RMS'] is not None else math.inf, reverse=True)[:10],
        'existing_BF16_diagnostic_budget': {'absolute_global_loss': .002, 'concatenated_per_rank_raw_gradient_relative_l2': .02},
        'existing_BF16_diagnostic_budget_pass': loss_error <= .002
            and all(r['gradient_diagnostics']['combined_relative_l2'] is not None and r['gradient_diagnostics']['combined_relative_l2'] <= .02 for r in ranks),
        'phase_rank_max_seconds': {k: [max(r['rows'][1][k] for r in result['per_rank']) for result in (control, candidate)] for k in PHASES},
        'phase_scope': 'Each phase rank max is descriptive; maxima need not be the same rank and must not be summed as a critical path.',
        'parent_wall_seconds': [read(j / 'receipt.json')['wall_seconds'] for j in (control_job, candidate_job)],
        'per_GPU': ranks, 'training_quality': 'unmeasured', 'higher_precision_accuracy': 'unchanged operation proof reused; fullmodel higherprecision unmeasured',
        'repeatability': 'One fresh matched pair; no repeats selected', 'whole6_training_DRAM_GB_s': None,
        'whole6_training_PCIe_wire_GB_s': None, 'evidence_sha256': {str(p): sha(p) for p in files},
        'limitations': ['Named exactness/rL2/Adam-state differences are diagnostics, not a training-quality judgment.',
            'Original CPU_input_layout counters are intentionally zero in candidate; nested CPU row-cache counters/bytes stay explicit.',
            'Row logical upload/group bytes are source-level staging accounting, not physical PCIe or DRAM counter traffic.',
            'Allocator peaks describe tensors/reservations; queue added-NVML cap admission and clean receipt are separate device-memory evidence.',
            'Board Joules cover only selected GPU boards and original measured interval; CPU/RAM/PSU/setup/warmup/state-export energy excluded.',
            'One batch0 prefix cannot establish changing-data stability, quality, convergence, repeatability or physical-limit saturation.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {32, 33})
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '2'
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.05):
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 1024**3 or time.monotonic() - began > 110:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    report = compare(args.control.resolve(), args.candidate.resolve())
    stop.set(); watcher.join(timeout=1)
    report['reader_sha256'] = sha(__file__)
    report['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'max_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'wall_seconds': time.monotonic() - began, 'RSS_cap_bytes': 1024**3, 'timeout_seconds': 110,
        'Torch_imports': 0, 'GPU_contexts': 0, 'model_loads': 0}
    with args.output.open('x') as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write('\n')
    print(json.dumps({k: report[k] for k in ('status', 'step_throughput_change_pct', 'step_board_energy_change_pct',
        'maximum_named_gradient_relative_l2', 'all_named_gradient_bytes_exact', 'all_local_adapter_AdamW_state_bytes_exact')}))


if __name__ == '__main__':
    main()
