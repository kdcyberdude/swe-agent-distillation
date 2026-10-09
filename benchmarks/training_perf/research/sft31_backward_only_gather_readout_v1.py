"""CPU-only audit/readout of the bounded six-rank gather component.

Uses archived source and traces, independently recomputes retained BF16 tensor
diagnostics. Failure receipts stay failures; no incomplete throughput point.
"""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import time

ROOT = Path(__file__).resolve().parents[3]
PLAN = ROOT / 'benchmarks/training_perf/research/sft31-backward-only-gather-v1-plan.json'
BEGAN = time.monotonic()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def bounded():
    assert time.monotonic() - BEGAN < 110, '110-second internal CPU budget'
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 2 * 1024**3


def tensor_sha(value):
    raw = memoryview(value.view(torch.uint8).numpy()).cast('B')
    digest = hashlib.sha256()
    for index in range(0, len(raw), 1024**2): digest.update(raw[index:index + 1024**2])
    return digest.hexdigest()


def numerical(a, b):
    assert a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape
    square_delta = square_reference = maximum = 0.
    mismatches = byte_mismatches = 0
    for left, right in zip(a.split(128, 0), b.split(128, 0)):
        assert torch.isfinite(left).all() and torch.isfinite(right).all()
        delta = right.double() - left.double()
        square_delta += float(delta.square().sum())
        square_reference += float(left.double().square().sum())
        maximum = max(maximum, float(delta.abs().max()))
        mismatches += int(torch.count_nonzero(delta))
        byte_mismatches += int(torch.count_nonzero(left.view(torch.uint8) != right.view(torch.uint8)))
        bounded()
    return {'shape': list(a.shape), 'dtype': str(a.dtype), 'finite': True,
        'byte_equal': byte_mismatches == 0, 'mismatch_elements': mismatches,
        'mismatching_bytes': byte_mismatches, 'max_abs': maximum,
        'relative_l2': math.sqrt(square_delta) / max(math.sqrt(square_reference), 1e-30),
        'error_rms': math.sqrt(square_delta / a.numel()),
        'control_sha256': tensor_sha(a), 'candidate_sha256': tensor_sha(b)}


def diagnostic_summary(rows):
    assert len(rows) == 6 and {r['rank'] for r in rows} == set(range(6))
    order = ['control', 'candidate', 'candidate', 'control']
    for row in rows:
        samples = row['paired_ABBA_component_seconds']
        assert [sample['mode'] for sample in samples] == order
        assert all(math.isfinite(s['seconds']) and 0 < s['seconds'] < 120 for s in samples)
    # All ranks barrier before each paired component; the maximum is the
    # conservative completing-rank interval, not a sum of overlapping ranks.
    samples = [{'mode': mode, 'maximum_rank_seconds': max(row['paired_ABBA_component_seconds'][i]['seconds'] for row in rows)}
               for i, mode in enumerate(order)]
    means = {mode: sum(s['maximum_rank_seconds'] for s in samples if s['mode'] == mode) / 2
             for mode in ('control', 'candidate')}
    return {'ABBA_maximum_rank_intervals': samples, 'two_interval_means_seconds': means,
            'component_relative_rate_change_pct': 100 * (means['control'] / means['candidate'] - 1),
            'scope': 'Warm synthetic component, two ABBA repetitions only; includes cloning, finite checks and synchronization. Separate later traces do not provide performance timing. No SFT speed, physical bandwidth or statistical confidence claim.'}


def verify(job_dir):
    job = json.loads((job_dir / 'job.json').read_text())
    receipt = json.loads((job_dir / 'receipt.json').read_text())
    expected_command = [argument.replace('{output}', str(job_dir / 'worker')) for argument in job['command']]
    assert receipt['label'] == job['label'] and receipt['command'] == expected_command
    assert job['kind'] == 'diagnostic' and job['gpus'] == list(range(6))
    assert job['timeout_seconds'] == 300 and job['worker_threads'] == 4
    evidence = {str(job_dir / p): sha(job_dir / p) for p in ('job.json', 'receipt.json', 'launch.json')}
    for original, digest in job['source_sha256'].items():
        archived = job_dir / 'sources' / digest
        assert sha(archived) == digest, original
        evidence[str(archived)] = digest
    plan_digest = job['source_sha256'][str(PLAN)]
    plan = json.loads((job_dir / 'sources' / plan_digest).read_text())
    assert all(job['source_sha256'][p] == h for p, h in plan['source_sha256'].items())
    if receipt['exit_code'] or receipt['timed_out']:
        log_path = job_dir / 'log.txt'
        text = log_path.read_text(errors='replace')
        matches = list(re.finditer(r'Traceback \(most recent call last\):', text))
        cause = text[matches[0].start():matches[0].start() + 6000] if matches else text[-6000:]
        evidence[str(log_path)] = sha(log_path)
        return {'status': 'failed execution; no component qualification or performance point',
            'receipt': receipt, 'first_retained_traceback_excerpt': cause,
            'partial_worker_files': sorted(p.name for p in (job_dir / 'worker').glob('*') if p.is_file()),
            'evidence_sha256': evidence}
    worker = job_dir / 'worker'
    source = next(p for p in plan['source_sha256'] if p.endswith('sft31_backward_only_gather_probe_v1.py'))
    namespace = {'__file__': source, '__name__': '_archived_gather_probe'}
    exec(compile((job_dir / 'sources' / plan['source_sha256'][source]).read_text(), source, 'exec'), namespace)
    assert not torch.cuda.is_initialized()
    expected = plan['expected_actual_collectives']; rows = []
    dense_hashes = set()
    from safetensors import safe_open
    for rank in range(6):
        report_path = worker / f'rank{rank}-report.json'
        row = json.loads(report_path.read_text())
        evidence[str(report_path)] = sha(report_path)
        assert row['rank'] == rank and row['diagnostic_timing'] is True
        assert row['plan_sha256'] == plan_digest and row['source_sha256'] == plan['source_sha256']
        assert row['weight_gather_byte_equal'] is True
        assert row['shard_shape'] == [3584, 5376] and row['chunk_rows'] == [1024, 603]
        assert row['native_spec']['shape'] == [21504, 5376]
        assert row['native_spec']['group_shape'] == [43008, 5376]
        assert row['native_spec']['group_stems'] == plan['operation']['native_group']
        assert row['native_spec']['output_slice'] == [0, 21504]
        assert row['native_spec']['checkpoint_stat'] == plan['checkpoint_identity']['stat']
        assert row['useful_worker_seconds'] <= 120 and row['peak_rss_bytes'] <= 4 * 1024**3
        assert row['allocator_peak_bytes'] <= 1.5 * 1024**3
        assert row['native_cache']['CPU_prepared_mirror_enabled'] is False
        assert row['native_cache']['CPU_prepared_bytes'] == 0
        assert row['whole_training_dram_gb_s'] is None and row['training_quality'] == 'unmeasured'
        dense_hashes.add(row['checkpoint_represented_BF16_sha256'])
        for path, digest in row['evidence_sha256'].items():
            assert Path(path).is_relative_to(worker) and sha(path) == digest
            evidence[path] = digest
        for scenario, count in expected.items():
            trace = worker / f'rank{rank}-{scenario}.trace.json'
            actual = namespace['trace_gathers'](trace)
            assert actual == row['actual_gathers'][scenario]
            assert actual['count'] == count
            assert actual['logical_input_bytes'] == count * 38535168
            assert actual['logical_output_bytes'] == count * 231211008
            assert all(r['args']['Rank'] == rank and r['matched_kernel']['args']['Out msg nelems'] == 115605504
                       for r in actual['records'])
        raw = worker / f'rank{rank}-component.safetensors'
        with safe_open(str(raw), framework='pt', device='cpu') as reader:
            assert set(reader.keys()) == {mode + '_' + key for mode in ('control', 'candidate')
                                         for key in ('output', 'input_gradient')}
            actual_numerics = {}
            for signal in ('output', 'input_gradient'):
                a, b = reader.get_tensor('control_' + signal), reader.get_tensor('candidate_' + signal)
                assert list(a.shape) == ([1627, 21504] if signal == 'output' else [1627, 5376])
                actual_numerics[signal] = computed = numerical(a, b)
                retained = row['numerical_diagnostics'][signal]
                for key in ('shape', 'dtype', 'byte_equal', 'control_sha256', 'candidate_sha256', 'mismatch_elements', 'max_abs'):
                    assert computed[key] == retained[key], (rank, signal, key)
                assert math.isclose(computed['relative_l2'], retained['relative_l2'], rel_tol=2e-5, abs_tol=1e-12)
                del a, b
        row['independent_retained_array_diagnostics'] = actual_numerics
        rows.append(row); gc.collect(); bounded()
    assert len(dense_hashes) == 1, 'All ranks must use the same represented dense checkpoint weight'
    total = {scenario: {'all_rank_kernel_count': sum(r['actual_gathers'][scenario]['count'] for r in rows),
                       'all_rank_logical_output_bytes': sum(r['actual_gathers'][scenario]['logical_output_bytes'] for r in rows)}
             for scenario in expected}
    assert total['control_input_vjp']['all_rank_logical_output_bytes'] - total['candidate_input_vjp']['all_rank_logical_output_bytes'] == 1387266048
    return {'status': 'component communication proof verified; whole-model integration unqualified',
        'scope': rows[0]['scope'], 'rank_count': 6, 'receipt': receipt,
        'actual_six_rank_collectives': total, 'per_rank': rows,
        'diagnostic_ABBA': diagnostic_summary(rows), 'dense_checkpoint_BF16_sha256': next(iter(dense_hashes)),
        'numerical_scope': 'Full represented BF16 component outputs/inputVJPs, compared directly; differences remain numerical diagnostics, not training-quality conclusions',
        'training_quality': 'unmeasured', 'whole_training_dram_gb_s': None, 'physical_pcie_gb_s': None,
        'integration_limits': ['One frozen gate projection, fixed row schedule and synthetic rank inputs; no checkpoint replay/LoRA/optimizer',
            'Full layer must retain norm/LoRA forward gathers and independently batch410projection backward needs',
            'Unequal token/chunk counts and checkpoint early-stop may deadlock per-operation collectives; a matched layer-level owner is required',
            'Frozen BF16 shard/version/lifetime must remain intact until all chunk VJPs finish; no allgather removal from backward',
            'Logical buffer reduction and two timing samples do not establish end-to-end SFT benefit or physical riser bandwidth'],
        'evidence_sha256': evidence}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {28, 29})
    import torch
    torch.set_num_threads(2)
    try:
        report = verify(args.job.resolve())
    except Exception as error:
        report = {'status': 'readout verification failed', 'error_type': type(error).__name__,
                  'error': str(error), 'job': str(args.job.resolve())}
    report.update(prepared_utc=datetime.now(timezone.utc).isoformat(),
                  readout_source_sha256=sha(__file__), cpu_seconds=time.monotonic() - BEGAN,
                  peak_readout_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  cuda_initialized=torch.cuda.is_initialized())
    bounded(); assert not report['cuda_initialized']
    with args.output.open('x') as stream: json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps({key: report[key] for key in ('status', 'cpu_seconds', 'peak_readout_rss_bytes')}))
