"""CPU-only local q.B FP64 references and selected native-VJP localization.

Default-off. Uses captured represented BF16 operands, before FSDP reduction.
No model loading, GPU contexts, quality trajectory or tolerance relaxation.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
PLAN = HERE / 'sft31-resume-20261008-gradient-capture-plan-v2.json'


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def exact_linear_quantiles(values, quantiles, torch):
    """Exact full-array linear interpolation without torch.quantile's size cap."""
    flat = values.flatten()
    require(flat.numel() > 0, 'Quantile input must contain represented values')
    ordered = torch.sort(flat).values
    ranks = quantiles * (flat.numel() - 1)
    lower, upper = ranks.floor().long(), ranks.ceil().long()
    return torch.lerp(ordered[lower], ordered[upper], ranks - lower)


def error_percentiles(error, torch):
    values = error.abs().flatten()
    quantiles = torch.tensor([.5, .9, .99, .999], dtype=torch.float64)
    if values.numel() <= 2**24:
        return torch.quantile(values, quantiles).tolist()
    return exact_linear_quantiles(values, quantiles, torch).tolist()


def metrics(actual, reference, torch, bounds=None):
    actual, reference = actual.double(), reference.double()
    require(actual.shape == reference.shape, 'Represented reference geometry differs')
    require(bool(torch.isfinite(actual).all() and torch.isfinite(reference).all()), 'Nonfinite local operand/reference')
    error = actual - reference
    reference_norm = float(reference.norm())
    error_norm, actual_norm = float(error.norm()), float(actual.norm())
    rms = reference_norm / math.sqrt(reference.numel())
    maximum = float(error.abs().max())
    relative = error_norm / reference_norm if reference_norm else (0. if not error_norm else None)
    cosine = float((actual * reference).sum()) / (actual_norm * reference_norm) if actual_norm * reference_norm else None
    indices = error.abs().flatten().topk(min(12, error.numel())).indices.tolist()
    result = {'shape': list(actual.shape), 'relative_l2': relative,
        'cosine': cosine, 'reference_RMS': rms, 'max_abs_error': maximum,
        'max_abs_error_over_reference_RMS': maximum / rms if rms else None,
        'abs_error_percentiles': error_percentiles(error, torch),
        'largest_error_flat_coordinates': [{'index': i, 'actual': float(actual.flatten()[i]),
            'reference': float(reference.flatten()[i]), 'error': float(error.flatten()[i])} for i in indices]}
    if bounds:
        result['predeclared_component_pass'] = (relative is not None and relative <= bounds['relative_l2']
            and cosine is not None and cosine >= bounds['cosine']
            and rms > 0 and maximum / rms <= bounds['max_abs_over_reference_RMS'])
    return result


def admitted(job, plan):
    receipt, launch, recipe, result = [read(job / name) for name in
        ('receipt.json', 'launch.json', 'job.json', 'worker/result.json')]
    require(receipt['reason'] == 'completed' and receipt['exit_code'] == 0
        and not receipt['timed_out'] and receipt['wall_seconds'] <= recipe['timeout_seconds'], 'No clean bounded capture lifetime')
    require(recipe['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6)), 'Capture must reserve all six training cards')
    require(launch['source_sha256'] == recipe['source_sha256']
        and launch['job_sha256'] == sha(job / 'job.json'), 'Executed capture recipe/source mismatch')
    require(recipe['diagnostic_timing'] and recipe['source_sha256'][str(PLAN)] == sha(PLAN), 'Missing diagnostic or immutable plan admission')
    require(recipe['source_sha256'] == dict(plan['source_sha256'], **{str(PLAN): sha(PLAN)}), 'Worker dependency admission differs')
    for path, digest in recipe['source_sha256'].items():
        require(sha(path) == digest, 'Capture source no longer matches: ' + path)
    mode = recipe['layout_mode']
    captures = []
    for rank in range(6):
        capture = read(job / f'worker/rank{rank}.gradient-capture.json')
        require(capture['rank'] == rank and capture['mode'] == mode
            and capture['source_sha256'] == plan['source_sha256']
            and capture['diagnostic_timing'] and capture['GPU_clone_bytes'] <= plan['capture']['GPU_clone_cap_bytes'][str(rank)], 'Capture identity/resources differ')
        require(capture['call_counts']['initial_forward.layer9.q.lora_B'] == 2
            and sum(e['event'] == 'qB_chunk_mm_backward' for e in capture['events']) == 2
            and sum(e['event'] == 'qB_full_leaf_pre_accumulation' for e in capture['events']) == 1, 'Not the original two-chunk/pre-reduction trace')
        ledger = plan['capture']['clone_accounting']['per_rank'][str(rank)]
        accounting = [e for e in capture['events'] if e['event'] == 'v2_full_clone_accounting']
        require(len(accounting) == 1 and accounting[0]['full_bound_bytes'] == ledger['full_bound_bytes']
            and accounting[0]['actual_clone_bytes'] == capture['GPU_clone_bytes']
            and capture['GPU_clone_bytes'] <= ledger['full_bound_bytes']
            and {k for k, v in ledger['records'].items() if v['required']} <= set(capture['tensor_sha256']),
            'Missing complete v2 clone accounting or mandatory original trace')
        captures.append(capture)
    return result, captures


def run(control, candidate, plan):
    control_result, control_capture = admitted(control, plan)
    candidate_result, candidate_capture = admitted(candidate, plan)
    require([c['mode'] for c in control_capture] == ['cpu'] * 6
        and [c['mode'] for c in candidate_capture] == ['gpu'] * 6, 'Ordered CPU/GPU arms required')
    for key in ('inputs_sha256', 'source_sha256', 'checkpoint_header_sha256', 'checkpoint_bytes',
                'uuids', 'lora_rank', 'lora_alpha', 'softmax', 'activation_storage'):
        require(control_result[key] == candidate_result[key], 'Common initial mathematical contract differs: ' + key)
    for left, right in zip(control_result['per_rank'], candidate_result['per_rank'], strict=True):
        require(left['initial_adapter_sha256'] == right['initial_adapter_sha256']
            and all(left['rows'][1][k] == right['rows'][1][k] for k in
                ('batch_index', 'batch_sha256', 'input_tokens', 'target_tokens', 'optimizer_step')), 'Common reset checkpoint/input/update differs')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ranks = []
    bounds = plan['local_reference']['component_bounds']
    for rank, (left_meta, right_meta) in enumerate(zip(control_capture, candidate_capture, strict=True)):
        paths = [job / f'worker/rank{rank}.gradient-capture.safetensors' for job in (control, candidate)]
        with safe_open(paths[0], framework='pt', device='cpu') as left, safe_open(paths[1], framework='pt', device='cpu') as right:
            require(set(left.keys()) == set(right.keys()) == set(left_meta['tensor_sha256']) == set(right_meta['tensor_sha256']), 'Incomplete matched raw captures')
            for reader, metadata in ((left, left_meta), (right, right_meta)):
                for key in reader.keys():
                    value = reader.get_tensor(key)
                    require(value.dtype == torch.bfloat16 and hashlib.sha256(memoryview(value.view(torch.uint8).numpy())).hexdigest()
                        == metadata['tensor_sha256'][key], 'Raw capture bytes differ: ' + key)
            changed = [key for key in left.keys() if left_meta['tensor_sha256'][key] != right_meta['tensor_sha256'][key]]
            local = []
            for mode, reader in (('cpu', left), ('gpu', right)):
                chunks = []
                for call in range(2):
                    prefix = f'initial_forward.layer9.q.lora_B.call{call}'
                    x = reader.get_tensor(prefix + '.X').reshape(-1, 32).double()
                    go = reader.get_tensor(prefix + '.actual_mm_gO').reshape(-1, 8192).double()
                    actual = reader.get_tensor(prefix + '.actual_chunk_weight_gradient')
                    require(x.shape[0] == go.shape[0] and actual.shape == (8192, 32), 'Actual original Linear contraction differs')
                    reference = go.transpose(0, 1) @ x
                    chunks.append(actual)
                    local.append({'mode': mode, 'call': call, 'original_mm_FP64_reference': metrics(actual, reference, torch, bounds),
                        'BF16_rounding_floor': metrics(reference.to(torch.bfloat16), reference, torch)})
                summed = (chunks[0].float() + chunks[1].float()).to(torch.bfloat16)
                leaf = reader.get_tensor('qB.full_leaf_gradient')
                local.append({'mode': mode, 'leaf_matches_sum_of_actual_two_BF16_chunk_contributions': torch.equal(leaf, summed),
                    'leaf_vs_chunk_sum': metrics(leaf, summed, torch)})
            result = {'rank': rank, 'changed_raw_keys': sorted(changed), 'local_qB_checks': local,
                'qB_inputs_equal': all(f'initial_forward.layer9.q.lora_B.call{i}.X' not in changed for i in range(2)),
                'qB_incoming_gradients_equal': all(f'initial_forward.layer9.q.lora_B.call{i}.actual_mm_gO' not in changed for i in range(2)),
                'qB_pre_reduction_leaf_comparison': metrics(right.get_tensor('qB.full_leaf_gradient'), left.get_tensor('qB.full_leaf_gradient'), torch)}
            if rank == 3:
                native = []
                for mode, reader in (('cpu', left), ('gpu', right)):
                    for call in range(2):
                        prefix = f'initial_forward.native.layer9.q.call{call}'
                        go = reader.get_tensor(prefix + '.gO').reshape(-1, 8192)
                        gi = reader.get_tensor(prefix + '.gI').reshape(-1, 5376)
                        weight = reader.get_tensor(prefix + '.weight_at_original_matmul')
                        rows = torch.tensor(sorted({0, go.shape[0] // 2, go.shape[0] - 1, *range(0, go.shape[0], max(1, go.shape[0] // 32))}))
                        columns = torch.tensor(sorted({0, 31, 32, 511, 512, 5375, *range(0, 5376, 84)}))
                        reference = go[rows].double() @ weight[:, columns].double()
                        native.append({'mode': mode, 'call': call, 'rows': rows.tolist(), 'columns': columns.tolist(),
                            'actual_saved_weight_input_VJP_FP64_reference': metrics(gi[rows][:, columns], reference, torch, bounds)})
                result['selected_native_input_VJP'] = native
                result['selected_boundary_differences'] = {key: metrics(right.get_tensor(key), left.get_tensor(key), torch)
                    for key in changed if any(key.startswith('initial_forward.layer' + str(layer) + '.') for layer in (9, 11))
                    and key.endswith(('.gY', '.gX_accumulated'))}
                weight_keys = [k for k in left.keys() if k.endswith(('.weight_at_original_matmul', '.native.layer9.weight'))]
                result['saved_weight_hashes'] = {mode: {k: meta['tensor_sha256'][k] for k in weight_keys}
                    for mode, meta in (('cpu', left_meta), ('gpu', right_meta))}
            ranks.append(result)
    return {'schema': 'sft31_resume_20261008_gradient_readout_v4', 'status': 'actual_pre_reduction_local_reference_readout',
        'jobs': {'control': str(control), 'candidate': str(candidate)}, 'ranks': ranks,
        'bounds_declared_before_capture': bounds,
        'scope': 'Original batch0 q.B actual chunk contractions and full local leaf before FSDP reduction; selected rank3 native input-VJP references use actual consumed weight, all8192 reduction terms, sampled output coordinates.',
        'causal_limit': 'Selected boundaries do not locate the globally first operator. CUDA cloning/hooks perturb lifetimes and schedules. Passing same-input local arithmetic does not qualify upstream gradients or erase retained +.03682033 NLL failure.',
        'source_fork': {'parent_reader': str(HERE / 'sft31_gpu_layout_gradient_readout_v3_resume_20261008.py'),
            'parent_reader_sha256': sha(HERE / 'sft31_gpu_layout_gradient_readout_v3_resume_20261008.py'),
            'change': 'Only diagnostic error-percentile evaluation above2**24 elements uses exact full-array sort/floor/ceil/linear interpolation. Small arrays retain torch.quantile. Numerical gates, operands, FP64 references and original capture-plan/recipe admission are unchanged.'},
        'training_quality': None, 'performance_claim': False,
        'evidence_sha256': {str(p): sha(p) for p in (PLAN, Path(__file__), control / 'receipt.json', candidate / 'receipt.json')}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--control', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    plan = read(PLAN)
    if not args.run:
        print(json.dumps({'status': 'source_prepared_only', 'GPU_calls': 0, 'plan': str(PLAN)}))
        sys.exit(0)
    require(args.control and args.candidate and args.output, 'Declare both retained capture jobs and exclusive output')
    cores = sorted(os.sched_getaffinity(0))[-2:]
    os.sched_setaffinity(0, cores)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '2'
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 170 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 6 * 1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    report = run(args.control.resolve(), args.candidate.resolve(), plan)
    stop.set()
    watcher.join(timeout=1)
    report['CPU_resources'] = {'max_ram_gib': 6, 'affinity': cores, 'elapsed_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'GPU_contexts': 0}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': report['status'], 'output': str(args.output), 'CPU_resources': report['CPU_resources']}))
