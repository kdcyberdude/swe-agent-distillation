"""Independent short full60 storage-owner pair reader; training quality unmeasured."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import threading
import time

HERE = Path(__file__).resolve().parent
SFT = HERE.parent / 'sft.py'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def candidate(job):
    result, receipt, manifest, launch = [read(path) for path in
        (job / 'worker/result.json', job / 'receipt.json', job / 'job.json', job / 'launch.json')]
    assert receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['reason'] == 'completed'
    assert manifest['kind'] == 'performance' and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6))
    assert launch['source_sha256'] == manifest['source_sha256']
    for digest in set(manifest['source_sha256'].values()):
        assert sha(job / 'sources' / digest) == digest, 'Archived admitted source changed'
    entry_path = HERE / 'sft31-packed-layer-owner-full-v1-entry.py'
    plan_path = HERE / 'sft31-packed-layer-owner-full-v1-plan.json'
    plan = read(job / 'sources' / manifest['source_sha256'][str(plan_path)])
    assert result['source_sha256'] == manifest['source_sha256'][str(SFT)]
    assert result['world_size'] == 6 and result['model'] == '31b' and len(result['per_rank']) == 6 and len(result['aggregate']) == 1
    assert not result['trajectory'] and not result['full_adapter_export'] and not result['diagnostic_timing'] and 'heldout_quality' not in result and result['profiled_repetition'] is None
    assert result['precision'] == 'QAT W4 forward/BF16 VJP' and result['attention'] == 'eager' and result['softmax'] == 'torch'
    assert result['activation_storage'] == 'cpu' and result['checkpoint_cache'] == 'none'
    assert result['native_prepared_cache'] == 'gpu_only' and result['native_host_input_cache'] == 'layer'
    qualification = result['native_layer_backward_storage']
    assert qualification['mode'] == 'original_axis_packed_layer_owner' and qualification['original_dense_shards_retained']
    assert qualification['entry_sha256'] == manifest['source_sha256'][str(entry_path)]
    assert qualification['training_quality'] == 'unmeasured' and qualification['measured_fullW_D2H_hashes'] == 0
    original = read(job / 'worker/result.sft-original.json')
    assert original['aggregate'] == result['aggregate'] and original['measured_loop'] == result['measured_loop']
    layers = {i: [row for row in plan['layouts'].values() if row['layer'] == i] for i in range(60)}
    ledgers = []
    for rank, report in enumerate(result['per_rank']):
        assert report['rank'] == rank and len(report['rows']) == 2
        metadata = read(job / f'worker/packed-full-owner-rank{rank}.json')
        assert metadata['rank'] == rank and metadata['status'] == 'FULL60_SHORT_SCREEN_EXECUTED'
        assert metadata['source_sha256'] == plan['source_sha256']
        assert metadata['plan_sha256'] == manifest['source_sha256'][str(plan_path)]
        assert metadata['entry_sha256'] == manifest['source_sha256'][str(entry_path)]
        assert set(metadata['CPU_reference_weight_sha256']) == set(plan['layouts']) and len(metadata['CPU_reference_weight_sha256']) == 410
        assert metadata['observer']['CPU_source_hash_count'] == 410
        assert metadata['observer']['CPU_source_hash_bytes'] == sum(row['shape'][0] * row['shape'][1] * 2 for row in plan['layouts'].values())
        transport = metadata['transport']
        assert transport['resident_local_packed_bytes'] == 2745862560
        assert transport['original_ignored_dense_local_bytes'] == plan['memory']['original_dense_local_bytes_by_rank'][rank]
        assert transport['CPU_setup_represented_reference_hashes'] == transport['warmup_D2H_full_weight_hashes'] == 410
        assert transport['measured_D2H_full_weight_hashes'] == 0 and transport['released'] and transport['live_resident_python_aliases_after_close'] == 0
        assert transport['warmup_layers_validated'] == list(reversed(range(60)))
        assert len(transport['updates']) == 2
        for ordinal, update in enumerate(transport['updates']):
            assert update['ordinal'] == ordinal and update['warmup'] == (ordinal == 0) and update['owner_idle_dense_aliases_gone']
            assert len(update['gathers']) == 60 and [g['layer'] for g in update['gathers']] == list(reversed(range(60)))
            for gather in update['gathers']:
                rows = layers[gather['layer']]
                assert gather['weight_data_collectives'] == 1
                assert gather['logical_gather_output_bytes'] == sum(math.ceil(row['shape'][0] / 6) * 6 * row['shape'][1] * 9 // 16 for row in rows)
                assert gather['retained_dense_bytes'] == sum(row['shape'][0] * row['shape'][1] * 2 for row in rows)
                assert gather['D2H_full_weight_hashes'] == (len(rows) if ordinal == 0 else 0)
        for ordinal, row in enumerate(report['rows']):
            assert row['repetition'] == ordinal and row['warmup'] == (ordinal == 0) and not row['profiled'] and row['optimizer_step'] == 1
            assert math.isfinite(row['global_loss_contribution']) and math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm'] > 0
            assert row['nonzero_lora_a_gradient_count'] == 0
            cache = row['native_prepared_cache_observation']
            assert cache['CPU_prepared_bytes'] == cache['CPU_peak_prepared_bytes'] == 0 and not cache['CPU_prepared_mirror_enabled']
            assert cache['no_CPU_mirror_device_index'] == rank and cache['CPU_input_layout_cache_enabled']
            assert cache['CPU_input_peak_layout_bytes'] <= 306561024 and cache['GPU_peak_layer_bytes'] <= 306561024
            phases = ('forward_seconds', 'backward_seconds', 'gradient_validation_clip_seconds', 'optimizer_seconds', 'final_sync_wait_seconds')
            assert all(math.isfinite(row[key]) and row[key] >= 0 for key in phases)
            assert math.isclose(sum(row[key] for key in phases), row['step_seconds'], rel_tol=1e-12)
        ledgers.append(transport)
    return result, manifest, launch, plan, ledgers


def main(control_job, candidate_job, output):
    began = time.monotonic()
    assert os.sched_getaffinity(0) == {34, 35}
    def guard():
        while True:
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 1024**3 or time.monotonic() - began > 110:
                os._exit(86)
            time.sleep(.05)
    threading.Thread(target=guard, daemon=True).start()
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    spec = importlib.util.spec_from_file_location('sealed_defaultoff_control_reader', HERE / 'sft31_gate_up_sft_readout_v1.py')
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    control, control_manifest, control_launch = old.completed(control_job, 'none')
    actual, manifest, launch, plan, ledgers = candidate(candidate_job)
    assert control_launch['uuids'] == launch['uuids'] == control['uuids'] == actual['uuids']
    assert control_manifest['cpu_threads'] == manifest['cpu_threads'] == 24 and control_manifest['max_ram_gib'] == manifest['max_ram_gib'] == 208
    for key in ('inputs_sha256', 'source_sha256', 'model_config_sha256', 'checkpoint_header_sha256', 'checkpoint_bytes', 'example_order', 'lora_rank', 'lora_alpha', 'torch', 'transformers'):
        assert control[key] == actual[key], 'Common training cohort changed: ' + key
    for path, digest in control_manifest['source_sha256'].items():
        assert manifest['source_sha256'].get(path) == digest, 'Shared pinned dependency changed: ' + path
    ranks = []
    for rank, (a, b) in enumerate(zip(control['per_rank'], actual['per_rank'])):
        assert a['initial_adapter_sha256'] == b['initial_adapter_sha256'] and a['parameter_names'] == b['parameter_names']
        assert len(a['parameter_names']) == 220
        ac, bc = a['rows'][1], b['rows'][1]
        assert ac['input_tokens'] == bc['input_tokens'] and ac['target_tokens'] == bc['target_tokens']
        ah, bh, metrics = hashlib.sha256(), hashlib.sha256(), []
        with safe_open(control_job / f'worker/rank{rank}.gradients.safetensors', framework='pt', device='cpu') as af, safe_open(candidate_job / f'worker/rank{rank}.gradients.safetensors', framework='pt', device='cpu') as bf:
            assert af.keys() == bf.keys() and len(af.keys()) == 220
            for index, name in enumerate(a['parameter_names']):
                x, y = af.get_tensor(f'parameter_{index}'), bf.get_tensor(f'parameter_{index}')
                assert x.shape == y.shape and x.dtype == y.dtype and torch.isfinite(x).all() and torch.isfinite(y).all()
                for h, value in ((ah, x), (bh, y)):
                    h.update(memoryview(value.contiguous().view(torch.uint8).numpy()).cast('B'))
                if 'lora_A' in name:
                    assert torch.count_nonzero(x) == torch.count_nonzero(y) == 0
                xd, yd = x.double(), y.double()
                error = yd - xd
                reference_norm, result_norm, error_norm = float(xd.norm()), float(yd.norm()), float(error.norm())
                metrics.append({'name': name, 'shape': list(x.shape), 'raw_bytes_exact': torch.equal(x.view(torch.uint8), y.view(torch.uint8)),
                    'unequal_elements': int((x != y).sum()), 'max_abs': float(error.abs().max()) if x.numel() else 0,
                    'error_RMS': float(error.square().mean().sqrt()) if x.numel() else 0,
                    'reference_RMS': float(xd.square().mean().sqrt()) if x.numel() else 0,
                    'relative_l2': error_norm / reference_norm if reference_norm else (0 if not error_norm else None),
                    'cosine': float((xd * yd).sum()) / reference_norm / result_norm if reference_norm and result_norm else (1 if not reference_norm and not result_norm else None)})
        assert ah.hexdigest() == ac['gradient_sha256'] and bh.hexdigest() == bc['gradient_sha256']
        ranks.append({'rank': rank, 'control_row': ac, 'candidate_row': bc, 'loss_difference': bc['global_loss_contribution'] - ac['global_loss_contribution'],
            'adapter_gradient_norm_difference': bc['adapter_grad_norm'] - ac['adapter_grad_norm'], 'named_gradient_diagnostics': metrics})
    a, b = control['aggregate'][0], actual['aggregate'][0]
    before, after = control['measured_loop'], actual['measured_loop']
    evidence = {str(path): sha(path) for job in (control_job, candidate_job) for path in
        [job / 'receipt.json', job / 'job.json', job / 'launch.json', *sorted((job / 'worker').glob('*.json')), *sorted((job / 'worker').glob('*.safetensors'))]}
    result = {'schema': 'sft31_packed_full60_short_pair_readout_v1', 'status': 'FULL60_STORAGE_LIFETIME_SHORT_SCREEN_EXECUTED',
        'control_job': str(control_job), 'candidate_job': str(candidate_job), 'per_rank': ranks, 'actual_transport_ledgers': ledgers,
        'warmup_represented_weight_hashes_checked_allranks': 2460, 'measured_fullW_D2H_exports_allranks': 0,
        'measured_layer_entry_weight_data_collectives_allranks': 360,
        'all_named_gradients_raw_bytes_exact': all(m['raw_bytes_exact'] for rank in ranks for m in rank['named_gradient_diagnostics']),
        'aggregate_loss_difference': b['loss'] - a['loss'], 'control_aggregate': a, 'candidate_aggregate': b,
        'control_measured_loop': before, 'candidate_measured_loop': after,
        'aggregate_step_time_reduction_pct': 100 * (1 - b['step_seconds'] / a['step_seconds']),
        'aggregate_step_speed_increase_pct': 100 * (a['step_seconds'] / b['step_seconds'] - 1),
        'aggregate_board_energy_reduction_pct': 100 * (1 - b['joules'] / a['joules']) if a['joules'] else None,
        'measured_loop_speed_increase_pct': 100 * (before['seconds'] / after['seconds'] - 1),
        'control_source_disclosure': plan['matched_control']['source_disclosure'],
        'numerical_scope': 'Represented operands byte-exact and original operator code retained; named-gradient/loss differences are short numerical diagnostics against ordinaryFSDP, not training quality or FP64 attention proof.',
        'training_quality': 'unmeasured', 'repeatability': 'one matched fresh pair', 'full_GRPO_or_32k': 'unmeasured',
        'whole_training_DRAM_bytes': None, 'PCIe_wire_GB_s': None, 'GPU_calls_by_reader': 0,
        'evidence_sha256': evidence, 'reader_source_sha256': sha(__file__),
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'CPU_RSS_peak_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'readout_wall_seconds': time.monotonic() - began}
    with output.open('x') as stream:json.dump(result, stream, indent=2, allow_nan=False);stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.control.resolve(), args.candidate.resolve(), args.output)
