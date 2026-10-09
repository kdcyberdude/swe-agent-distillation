"""CPU-only readout of the retained two-layer owner/checkpoint diagnostic."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import sys


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def compare_tensor(a, b, kind, tolerance):
    import torch
    require(a.shape == b.shape and a.dtype == b.dtype, 'Array shape/dtype changed')
    require(torch.isfinite(a).all() and torch.isfinite(b).all(), 'Nonfinite result')
    x, y = a.double().reshape(-1), b.double().reshape(-1)
    nx, ny = x.norm().item(), y.norm().item()
    require(nx > 0 and ny > 0, 'Zero gradient/output')
    delta = x - y
    relative = delta.norm().item() / ny
    cosine = x.dot(y).item() / (nx * ny)
    rms = ny / math.sqrt(y.numel())
    maximum = delta.abs().max().item()
    limit = tolerance['output_relative_l2' if kind == 'output' else 'gradient_relative_l2']
    return {'relative_l2': relative, 'cosine': cosine, 'reference_rms': rms,
        'max_abs': maximum, 'max_error_over_reference_rms': maximum / rms,
        'raw_bytes_exact': torch.equal(a.view(torch.uint8), b.view(torch.uint8)),
        'unequal_elements': int(a.ne(b).sum()),
        'numerically_qualified': relative <= limit and cosine >= tolerance['cosine_min']
            and maximum / rms <= tolerance['max_error_over_reference_rms_max']}


def first_errors(paths):
    errors = []
    pattern = re.compile(r'(?:RuntimeError|AssertionError|ValueError|TypeError|KeyError|AttributeError|CheckpointError|DistBackendError):')
    for path in paths:
        if not path.exists():
            continue
        lines = path.read_text(errors='replace').splitlines()
        for index, line in enumerate(lines):
            if pattern.search(line) and not re.search(r'\braise\b', line):
                errors.append({'path': str(path), 'line': index + 1, 'text': line,
                    'preceding_context': lines[max(0, index - 8):index]})
                break
    return errors


def analyze(job):
    receipt_path = job / 'receipt.json'
    if not receipt_path.exists():
        return {'status': 'PENDING_NO_TERMINAL_RECEIPT', 'job': str(job)}
    receipt, launch, manifest = read(receipt_path), read(job / 'launch.json'), read(job / 'job.json')
    worker = job / 'worker'
    retained = [job / name for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt')]
    retained += sorted(worker.rglob('*.json')) if worker.exists() else []
    retained += sorted(worker.rglob('*.txt')) if worker.exists() else []
    evidence = {str(p): sha(p) for p in retained if p.is_file()}
    for original, digest in manifest['source_sha256'].items():
        archive = job / 'sources' / digest
        require(archive.is_file() and sha(archive) == digest, 'Missing/changed archived source: ' + original)
        evidence[str(archive)] = digest
    result = {'schema': 'sft31_two_layer_owner_checkpoint_readout_v1', 'job': str(job),
        'receipt': receipt, 'launch': {k: launch.get(k) for k in ('cores', 'gpus', 'uuids', 'boot_id', 'loaded_driver', 'environment')},
        'source_snapshots_verified': len(manifest['source_sha256']),
        'diagnostic_timing': True, 'training_quality': 'UNMEASURED', 'whole_training_dram_gb_s': None,
        'scope': 'Actual checkpoint decoder4 sliding/5 full K=V subset; not full60-layer loader, SFT objective/optimizer, training quality or speed.',
        'evidence_sha256': evidence}
    if receipt['exit_code'] != 0 or receipt['timed_out'] or receipt.get('resource_violation'):
        result.update(status='INTEGRATION_GATE_FAILED_NO_NUMERICAL_QUALIFICATION',
            errors=first_errors([worker / 'control/log.txt', worker / 'candidate/log.txt', job / 'log.txt']),
            completed_rank_results={mode: sorted(p.name for p in (worker / mode).glob('rank*.result.json')) for mode in ('control', 'candidate')},
            numerical_qualification=None,
            limitations=['Failure records do not establish successful checkpoint/owner order, numerical accuracy or resource peaks; preserve raw failure and diagnose first supported cause before another full-model load.'])
        return result
    require(receipt['reason'] == 'completed' and launch['gpus'] == list(range(6)) and len(launch['cores']) <= 18, 'Admission/terminal scope changed')
    plan, comparison = read(worker / 'plan.json'), read(worker / 'comparison.json')
    tolerance = plan['tolerances_predeclared']
    require(tolerance == comparison['tolerances_predeclared'], 'Declared tolerances changed')
    require(comparison['diagnostic_timing'] is True, 'Diagnostic timing must stay excluded')
    require(comparison['peak_summed_native_rss_bytes'] <= 48 * 1024**3
        and all(v <= 8192 for v in comparison['peak_board_increment_mib'].values()), 'Resource cap violated')
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    records = []
    for rank in range(6):
        control = read(worker / 'control' / f'rank{rank}.result.json')
        candidate = read(worker / 'candidate' / f'rank{rank}.result.json')
        require(control['rank'] == candidate['rank'] == rank and control['mode'] == 'control'
            and candidate['mode'] == 'candidate' and len(control['cases']) == len(candidate['cases']) == 2, 'Rank/case identity changed')
        require(max(control['setup_allocator_peak_bytes'], candidate['setup_allocator_peak_bytes']) <= 5 * 1024**3, 'Setup allocator exceeded')
        for case in range(2):
            c, d = control['cases'][case], candidate['cases'][case]
            require(c['initial_adapter_sha256'] == d['initial_adapter_sha256'], 'Initial LoRA state differs')
            require(c['tokens'] == d['tokens'] == plan['cases'][case]['tokens_per_rank'][rank]
                and c['input_requires_grad'] == d['input_requires_grad'] == plan['cases'][case]['input_requires_grad'], 'Fixture differs')
            require(max(c['allocator_peak_bytes'], d['allocator_peak_bytes']) <= 5 * 1024**3, 'Case allocator exceeded')
            events = d['events']
            acquire = [(i, e) for i, e in enumerate(events) if e['event'] == 'owner_acquire']
            release = [(i, e) for i, e in enumerate(events) if e['event'] == 'owner_release']
            require([e['layer'] for _, e in acquire] == [5, 4] and [e['layer'] for _, e in release] == [5, 4], 'Acquire/release layer order differs')
            for cursor, (index, event) in enumerate(acquire):
                require(event['cursor'] == cursor, 'Extra/replayed gather')
                pre = next(i for i, e in enumerate(events) if e['event'] == 'fsdp_pre_backward' and e['layer'] == event['layer'])
                require(index < pre, 'Acquire did not precede observed FSDP pre-backward')
            pre4 = next(i for i, e in enumerate(events) if e['event'] == 'fsdp_pre_backward' and e['layer'] == 4)
            require(acquire[1][0] < release[0][0] < pre4 and release[1][0] > release[0][0], 'Prior-layer release/staging order differs')
            require(all(e['live_dense_python_aliases'] == 0 for _, e in release), 'Dense alias survives')
            require(all(any(e['event'] == 'decoder_forward' and e['layer'] == layer and e['phase'] == 'backward' for e in events) for layer in (4, 5)), 'Real decoder replay not exercised')
            slots = d['saved_tensor_slots_by_phase_type_shape']
            require(any(':pack:DTensor:' in k for k in slots) and any(':unpack:DTensor:' in k for k in slots), 'Saved-DTensor checkpoint path not exercised')
            observations = d['owner_observations']
            require(len(observations) == 2 * (case + 1), 'Observation count changed')
            for observation, expected in zip(observations[-2:], reversed(plan['layers'])):
                require(observation['layer'] == expected['actual_layer']
                    and observation['logical_gather_output_bytes'] == expected['padded_gather_output_bytes']
                    and observation['retained_dense_bytes'] == expected['dense_bf16_bytes'], 'Actual owner accounting differs')
            paths = [worker / mode / f'rank{rank}.case{case}.safetensors' for mode in ('control', 'candidate')]
            a, b = [load_file(str(p)) for p in paths]
            require(a.keys() == b.keys() and {'output'}.issubset(a.keys()), 'Array set changed')
            require(('input_vjp' in a) == (case == 0) and len([n for n in a if 'lora_' in n]) == 6, 'LoRA/input gradient set changed')
            metrics = {name: compare_tensor(b[name], a[name], 'output' if name == 'output' else 'gradient', tolerance) for name in a}
            claimed = next(row for row in comparison['comparisons'] if row['rank'] == rank and row['case'] == case)
            for name, actual in metrics.items():
                for key, value in actual.items():
                    retained_value = claimed['metrics'][name][key]
                    require(value == retained_value if isinstance(value, (bool, int)) else math.isclose(value, retained_value, rel_tol=1e-12, abs_tol=1e-15), 'Controller metric mismatch: ' + name + '/' + key)
            records.append({'rank': rank, 'case': case, 'tokens': c['tokens'], 'token_chunks': c['token_chunks'],
                'metrics': metrics, 'numerically_qualified': all(m['numerically_qualified'] for m in metrics.values()),
                'owner_acquire_layers': [5, 4], 'owner_release_layers': [5, 4],
                'event_note': 'acquire is logged at method entry; inherited acquire then releases preceding layer before new pack/gather. release5 is observed before FSDP pre-backward4.',
                'real_decoder_replay_layers': [4, 5], 'saved_dtensor_slots': {k: v for k, v in slots.items() if ':DTensor:' in k},
                'latest_owner_observations': observations[-2:], 'control_allocator_peak_bytes': c['allocator_peak_bytes'],
                'candidate_allocator_peak_bytes': d['allocator_peak_bytes']})
            evidence.update({str(p): sha(p) for p in paths})
            del a, b
    qualified = all(row['numerically_qualified'] for row in records)
    require(qualified == comparison['numerically_qualified'], 'Numerical aggregate mismatch')
    result.update(status='SUBSET_NUMERICAL_INTEGRATION_QUALIFIED' if qualified else 'SUBSET_EXECUTED_NUMERICAL_THRESHOLDS_NOT_QUALIFIED',
        numerical_qualification=qualified, tolerances_predeclared=tolerance, rank_cases=records,
        all_arrays_raw_bytes_exact=all(m['raw_bytes_exact'] for row in records for m in row['metrics'].values()),
        peak_summed_native_rss_bytes=comparison['peak_summed_native_rss_bytes'],
        peak_board_increment_mib=comparison['peak_board_increment_mib'],
        elapsed_seconds_diagnostic_only=comparison['elapsed_seconds_diagnostic_only'],
        limitations=['Full60/410 ordering/loader, long-context and late shared-KV topology remain unqualified.',
            'Nonzero random LoRA state and synthetic incoming VJP test integration math; no SFT loss/optimizer or heldout training-quality qualification.',
            'Recorded Python alias release is not a physical CUDA storage reclamation measurement; same-stream safety remains the sealed source contract.',
            'Elapsed timing and logical owner bytes are diagnostic; no end-to-end speed, power, PCIe wire or DRAM-bandwidth claim.'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = analyze(args.job.resolve())
    if data['status'].startswith('PENDING'):
        print(json.dumps(data)); sys.exit(0)
    data['reader_source_sha256'] = {str(Path(__file__).resolve()): sha(Path(__file__))}
    data['reader_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    require(data['reader_peak_rss_bytes'] <= 1024**3, 'CPU readout exceeded1GiB RSS')
    with args.output.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': data['status'], 'output': str(args.output.resolve()), 'sha256': sha(args.output)}))
