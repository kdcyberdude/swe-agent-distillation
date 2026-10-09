"""Independent CPU readout of the bounded two-layer packed-owner integration."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main(job, output):
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {34, 35}
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    spec = importlib.util.spec_from_file_location('original_cpu_metrics', HERE / 'sft31_layer_owner_checkpoint_probe_v1.py')
    original = importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
    receipt, worker = read(job / 'receipt.json'), job / 'worker'
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert receipt['gpus'] == list(range(6))
    plan = read(worker / 'plan.json')
    assert plan['schema'] == 'sft31_packed_two_layer_owner_admission_v1'
    for path, expected in plan['source_sha256'].items():
        assert sha(path) == expected, 'Source changed: ' + path
    expected_weights = plan['represented_weight_sha256']
    layers = {row['actual_layer']: row for row in plan['layers']}
    saved_comparison = read(worker / 'comparison.json')
    assert saved_comparison['tolerances_predeclared'] == original.TOLERANCE
    evidence = {str(job / 'receipt.json'): sha(job / 'receipt.json'), str(worker / 'plan.json'): sha(worker / 'plan.json'),
                str(worker / 'comparison.json'): sha(worker / 'comparison.json')}
    ranks, numeric, named_tensors = [], [], 0
    for rank in range(6):
        control_path, candidate_path = [worker / mode / f'rank{rank}.result.json' for mode in ('control', 'candidate')]
        control, candidate = read(control_path), read(candidate_path)
        for mode, report, path in [('control', control, control_path), ('candidate', candidate, candidate_path)]:
            assert report['rank'] == rank and report['mode'] == mode and len(report['cases']) == 2
            assert report['setup_allocator_peak_bytes'] <= 5 * 1024**3
            cache = report['native_cache']
            assert cache['CPU_prepared_bytes'] == cache['CPU_peak_prepared_bytes'] == 0
            assert not cache['CPU_prepared_mirror_enabled'] and cache['CPU_input_layout_cache_enabled']
            assert cache['CPU_input_peak_layout_bytes'] <= 306561024 and cache['GPU_peak_layer_bytes'] <= 306561024
            evidence[str(path)] = sha(path)
        transport_path = worker / 'candidate' / f'rank{rank}.packed-transport.json'
        transport = read(transport_path)['transport']; evidence[str(transport_path)] = sha(transport_path)
        assert transport['resident_local_bytes'] == 94968720
        assert transport['represented_weight_sha256'] == expected_weights
        assert transport['released'] and transport['live_resident_python_aliases_after_close'] == 0
        assert [g['layer'] for g in transport['gathers']] == [5, 4, 5, 4]
        for gather in transport['gathers']:
            layer = layers[gather['layer']]
            assert gather['weight_data_collectives'] == 1
            assert gather['logical_gather_output_bytes'] == layer['logical_padded_packed_gather_bytes']
            assert gather['retained_dense_bytes'] == layer['dense_bf16_bytes']
            assert gather['resident_local_packed_bytes'] == 94968720
            assert gather['represented_weight_sha256'] == {p['stem']: expected_weights[p['stem']] for p in layer['projections']}
        for case in range(2):
            a, b = control['cases'][case], candidate['cases'][case]
            assert a['initial_adapter_sha256'] == b['initial_adapter_sha256']
            assert a['tokens'] == b['tokens'] == plan['cases'][case]['tokens_per_rank'][rank]
            assert b['allocator_peak_bytes'] <= 5 * 1024**3
            events = b['events']
            assert [e['layer'] for e in events if e['event'] == 'owner_acquire'] == [5, 4]
            for cursor, layer in enumerate([5, 4]):
                acquire = next(i for i, e in enumerate(events) if e == {'event': 'owner_acquire', 'layer': layer, 'cursor': cursor})
                before = next(i for i, e in enumerate(events) if e['event'] == 'fsdp_pre_backward' and e['layer'] == layer)
                assert acquire < before
                assert any(e['event'] == 'decoder_forward' and e['phase'] == 'backward' and e['layer'] == layer for e in events)
            assert all(e['live_dense_python_aliases'] == 0 for e in events if e['event'] == 'owner_release')
            slots = b['saved_tensor_slots_by_phase_type_shape']
            assert any(':pack:DTensor:' in key for key in slots) and any(':unpack:DTensor:' in key for key in slots)
            files = [worker / mode / f'rank{rank}.case{case}.safetensors' for mode in ('control', 'candidate')]
            reference, actual = [load_file(str(path)) for path in files]
            assert reference.keys() == actual.keys()
            assert len(reference) == (8 if case == 0 else 7)
            named_tensors += len(reference)
            metrics = {}
            for name in reference:
                assert torch.isfinite(reference[name]).all() and torch.isfinite(actual[name]).all()
                assert reference[name].ne(0).any() and actual[name].ne(0).any()
                metrics[name] = original.tensor_summary(actual[name], reference[name], 'output' if name == 'output' else 'gradient')
            retained = next(row for row in saved_comparison['comparisons'] if row['rank'] == rank and row['case'] == case)
            for name, fields in metrics.items():
                for key, value in fields.items():
                    recorded = retained['metrics'][name][key]
                    if isinstance(value, float):
                        assert math.isclose(value, recorded, rel_tol=1e-12, abs_tol=1e-12), 'CPU reduction discrepancy: ' + name + '/' + key
                    else:
                        assert value == recorded, 'Raw arrays do not reproduce retained diagnostics: ' + name + '/' + key
            numeric.append({'rank': rank, 'case': case, 'metrics': metrics,
                'old_predeclared_numerical_gate': all(row['numerically_qualified'] for row in metrics.values()),
                'classification': 'Whole-layer diagnostic against ordinaryFSDP; nativeattention/scheduling differences are not new transport arithmetic or quality evidence.'})
            for path in files: evidence[str(path)] = sha(path)
            del reference, actual
        ranks.append({'rank': rank, 'original_dense_local_bytes': transport['original_ignored_dense_local_bytes'],
            'resident_packed_bytes': transport['resident_local_bytes'], 'gathers': transport['gathers'],
            'resident_released': True, 'original_checkpoint_hook_saved_slot_lifetimes_pass': True})
        assert time.monotonic() - started < 110
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 2 * 1024**3
    assert named_tensors == 90
    report = {'schema': 'sft31_packed_layer_owner_actual_readout_v1', 'status': 'ACTUAL_STORAGE_TRANSPORT_GATE_PASS',
        'job': str(job), 'ranks': ranks, 'numerical_diagnostics': numeric,
        'checked_full_forwards': 12, 'checked_named_raw_output_input_and_LoRA_tensors': named_tensors,
        'checked_candidate_represented_weight_hashes': 156, 'checked_layer_entry_data_collectives': 24,
        'old_predeclared_numerical_gate': all(row['old_predeclared_numerical_gate'] for row in numeric),
        'original_control': 'OrdinaryFSDP unchanged; not a dense-owner incremental compression performance comparison',
        'affected_operation_gate': 'All13 original representedBF16 weights exact at every candidate acquisition; one compressed layer-entry gather and original native VJP/hooks/saved slots/lifetime observed',
        'training_quality': 'unmeasured', 'full60_training': 'unmeasured', 'whole_training_dram_gb_s': None,
        'whole_training_speedup': None, 'incremental_compression_layer_speedup': None, 'diagnostic_timing': True,
        'observed_resources': {key: saved_comparison[key] for key in ('peak_summed_native_rss_bytes', 'peak_board_increment_mib', 'elapsed_seconds_diagnostic_only')},
        'reader': {'CPU_affinity': sorted(os.sched_getaffinity(0)), 'threads': 2, 'wall_seconds': time.monotonic() - started,
                   'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'source_sha256': sha(__file__)},
        'evidence_sha256': evidence, 'limits': plan['limitations']}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.job, args.output)
