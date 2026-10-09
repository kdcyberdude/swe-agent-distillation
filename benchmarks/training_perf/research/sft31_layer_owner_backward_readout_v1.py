"""CPU-only first-difference readout of the sealed actual backward trace."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def tensor(path, key):
    from safetensors import safe_open
    with safe_open(path, framework='pt', device='cpu') as reader:
        return reader.get_tensor(key)


def keys(path):
    from safetensors import safe_open
    with safe_open(path, framework='pt', device='cpu') as reader:
        return set(reader.keys())


def metrics(candidate, reference):
    import torch
    require(candidate.shape == reference.shape and torch.isfinite(candidate).all()
        and torch.isfinite(reference).all(), 'Shape/nonfinite boundary')
    exact = candidate.dtype == reference.dtype and torch.equal(candidate.view(torch.uint8), reference.view(torch.uint8))
    if exact:
        return {'raw_bytes_exact': True, 'shape': list(reference.shape), 'dtype': str(reference.dtype)}
    a, b = candidate.double().reshape(-1), reference.double().reshape(-1)
    delta = a - b; na, nb = a.norm().item(), b.norm().item()
    maximum = delta.abs().max().item(); rms = nb / math.sqrt(b.numel())
    return {'raw_bytes_exact': False if candidate.dtype == reference.dtype else None,
        'shape': list(reference.shape), 'dtype': str(reference.dtype),
        'relative_l2': delta.norm().item() / nb if nb else None,
        'cosine': a.dot(b).item() / (na * nb) if na and nb else None,
        'max_abs': maximum, 'reference_rms': rms,
        'max_error_over_reference_rms': maximum / rms if rms else None,
        'unequal_elements': int(candidate.ne(reference).sum())}


def guard(start):
    require(time.monotonic() - start < 110, '110s CPU readout cap')
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 4 * 1024**3, '4GiB CPU readout cap')


def compare(paths, name):
    a, b = [tensor(path, name) for path in paths]
    result = metrics(b, a)
    del a, b
    return result


def fields(event):
    if event['event'] == 'tensor_gradient':
        return [event['name']]
    if event['event'] == 'primitive_backward_enter':
        return [event['key'] + '.gO']
    if event['event'] == 'primitive_backward_exit':
        return [event['key'] + '.gI']
    if event['event'] == 'arithmetic_backward':
        return [event['key'] + suffix for suffix in ('.gO0', '.gI0', '.gI1')]
    return []


def affected_reference(job, rank, key, records, paths, weights, start):
    import torch
    record = records[0][key]
    result = {'rank': rank, 'key': key, 'kind': record['kind'],
        'predeclared': 'FP64 represented-operand local VJP; compare relativeL2,cosine,maxAbs/RMS and once-rounded BF16. Preserve original gate; this is not training quality.', 'implementations': {}}
    if record['kind'] == 'native':
        from safetensors import safe_open
        from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
        from compressed_tensors.quantization import QuantizationConfig
        plan = read(job / 'worker/plan.json'); checkpoint = Path(plan['checkpoint_identity']['path'])
        config = read(checkpoint.with_name('config.json'))
        scheme = QuantizationConfig.model_validate(config['quantization_config']).config_groups['group_0']
        stem = record['stem']
        with safe_open(checkpoint, framework='pt', device='cpu') as reader:
            packed = {name: reader.get_tensor(stem + '.' + name) for name in ('weight_packed', 'weight_scale', 'weight_shape')}
            w = PackedQuantizationCompressor.decompress(packed, scheme)['weight'].to(torch.bfloat16).contiguous()
        del packed; gc.collect()
        digest = hashlib.sha256(memoryview(w.view(torch.uint8).numpy())).hexdigest()
        require(all(digest == weights[mode][stem]['sha256'] for mode in ('control', 'candidate')), 'Actual represented W reconstruction differs')
        result['checkpoint_represented_weight_sha256'] = digest
        for mode, path in zip(('control', 'candidate'), paths):
            g, actual = tensor(path, key + '.gO'), tensor(path, key + '.gI')
            incoming = g.double().reshape(-1, g.shape[-1]); reference = torch.empty(actual.numel(), dtype=torch.double).reshape(-1, w.shape[1])
            for col in range(0, w.shape[1], 512):
                guard(start); reference[:, col:col + 512] = incoming @ w[:, col:col + 512].double()
            reference = reference.reshape(actual.shape)
            result['implementations'][mode] = {'against_FP64_actual_operand_VJP': metrics(actual, reference),
                'against_FP64_once_rounded_BF16': metrics(actual, reference.to(torch.bfloat16))}
            del g, actual, incoming, reference; gc.collect()
        del w
    elif record['kind'] == 'norm':
        for mode, path in zip(('control', 'candidate'), paths):
            x, g, actual = [tensor(path, key + suffix) for suffix in ('.X', '.gO', '.gI')]
            x, g = x.double(), g.double()
            w = tensor(path, key + '.W').double() if key + '.W' in keys(path) else torch.ones(x.shape[-1], dtype=torch.double)
            upstream = g * w; inverse = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            reference = inverse * upstream - x * inverse.pow(3) * (upstream * x).mean(-1, keepdim=True)
            result['implementations'][mode] = {'against_FP64_smooth_RMSNorm_VJP': metrics(actual, reference),
                'against_FP64_once_rounded_BF16': metrics(actual, reference.to(torch.bfloat16))}
            del x, g, actual, w, upstream, inverse, reference; gc.collect()
        result['limits'] = 'Smooth RMSNorm reference uses represented BF16 operands and epsilon1e-6. It does not model each FP32/BF16 rounding step of the frozen local Torch VJP or prove finite-precision kernel derivative identity.'
    else:
        result['status'] = 'LOCALIZED_ARITHMETIC_REFERENCE_PENDING'
    return result


def run(job):
    start = time.monotonic(); receipt = read(job / 'receipt.json')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and not receipt.get('resource_violation'), 'Failed trace cannot qualify numerical boundaries')
    manifest, launch = read(job / 'job.json'), read(job / 'launch.json')
    require(launch['gpus'] == list(range(6)) and len(launch['cores']) <= 18, 'Allocation changed')
    completion = read(job / 'worker/trace-completion.json')
    require(completion['peak_summed_native_rss_bytes'] <= 48 * 1024**3
        and all(v <= 8192 for v in completion['peak_board_increment_mib'].values()), 'Resource cap violated')
    evidence = {str(job / name): sha(job / name) for name in ('receipt.json', 'job.json', 'launch.json')}
    for original, digest in manifest['source_sha256'].items():
        path = job / 'sources' / digest; require(sha(path) == digest, 'Archived source changed: ' + original)
        evidence[str(path)] = digest
    import torch
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    require(not torch.cuda.is_initialized(), 'Offline reader initialized CUDA')
    ranks, selected = [], None
    for rank in range(6):
        guard(start)
        directories = [job / 'worker' / mode for mode in ('control', 'candidate')]
        raw = [read(path / f'rank{rank}.backward.json') for path in directories]
        ordinary = [read(path / f'rank{rank}.result.json') for path in directories]
        require(ordinary[0]['initial_adapter_sha256'] == ordinary[1]['initial_adapter_sha256'], 'Initial adapter state differs')
        require(all(record['case'] == 1 for record in ordinary), 'Original case changed')
        paths = [path / f'rank{rank}.backward.safetensors' for path in directories]
        for path, record in zip(paths, raw):
            guard(start); require(sha(path) == record['array_sha256'], 'Raw boundary arrays changed')
            evidence[str(path)] = record['array_sha256']
        records = [{r['key']: r for r in value['records']} for value in raw]
        require(records[0].keys() == records[1].keys(), 'Original operation identity differs')
        weights = {mode: value['represented_weight_sha256'] for mode, value in zip(('control', 'candidate'), raw)}
        require(weights['control'].keys() == weights['candidate'].keys() and len(weights['control']) == 13, 'Represented weight count differs')
        require(all(weights['control'][stem]['sha256'] == weights['candidate'][stem]['sha256'] for stem in weights['control']), 'Represented weights differ')
        forward = []
        for key, control in records[0].items():
            candidate = records[1][key]
            for name in ('input_sha256', 'output_sha256', 'operand_sha256'):
                if name in control:
                    require(control[name] == candidate[name], 'Forward actual operand/output differs: ' + key)
            if control['kind'] == 'norm':
                for suffix in ('.X', '.Y', '.W'):
                    if key + suffix in keys(paths[0]):
                        require(compare(paths, key + suffix)['raw_bytes_exact'], 'Norm forward operand differs')
            forward.append(key)
        available = [keys(path) for path in paths]; require(available[0] == available[1], 'Actual boundary keyset differs')
        cache, differences, first, first_local = {}, [], None, None
        for index, event in enumerate(raw[0]['actual_backward_order']):
            guard(start)
            for name in fields(event):
                if name not in available[0]:
                    continue
                if name not in cache:
                    cache[name] = compare(paths, name)
                if not cache[name]['raw_bytes_exact']:
                    point = {'control_event_index': index, 'event': event, 'array': name, 'metrics': cache[name]}
                    differences.append(point)
                    if first is None:
                        first = point
            if event['event'] == 'primitive_backward_exit' and event['key'] + '.gI' in available[0]:
                key = event['key']; incoming = cache.get(key + '.gO') or compare(paths, key + '.gO')
                if not cache[key + '.gI']['raw_bytes_exact'] and incoming['raw_bytes_exact'] and first_local is None:
                    first_local = {'key': key, 'kind': records[0][key]['kind'], 'control_event_index': index,
                        'incoming_raw_bytes_exact': True, 'local_result': cache[key + '.gI']}
                    if selected is None:
                        selected = (rank, key)
        ranks.append({'rank': rank, 'tokens': ordinary[0]['tokens'], 'chunks': math.ceil(ordinary[0]['tokens'] / 1024),
            'common_forward_and_represented_weights_verified': True,
            'first_observed_different_gradient': first, 'first_shared_incoming_different_primitive_result': first_local,
            'different_gradient_count': len({p['array'] for p in differences}), 'differences_in_control_backward_order': differences,
            'actual_order_equal': raw[0]['actual_backward_order'] == raw[1]['actual_backward_order'],
            'backward_events': {mode: value['actual_backward_order'] for mode, value in zip(('control', 'candidate'), raw)},
            'represented_weights': weights})
        del raw, ordinary, records; gc.collect()
    reference = None
    if selected:
        rank, key = selected; directories = [job / 'worker' / mode for mode in ('control', 'candidate')]
        raw = [read(path / f'rank{rank}.backward.json') for path in directories]
        records = [{r['key']: r for r in value['records']} for value in raw]
        paths = [path / f'rank{rank}.backward.safetensors' for path in directories]
        weights = {mode: value['represented_weight_sha256'] for mode, value in zip(('control', 'candidate'), raw)}
        reference = affected_reference(job, rank, key, records, paths, weights, start)
    for path in (job / 'worker').rglob('*.json'):
        evidence[str(path)] = sha(path)
    guard(start); require(not torch.cuda.is_initialized(), 'Offline reader initialized CUDA')
    return {'schema': 'sft31_actual_backward_first_difference_readout_v1', 'job': str(job), 'rank_results': ranks,
        'first_shared_incoming_different_primitive_FP64': reference, 'trace_resources': completion,
        'original_numerical_gate': False, 'tolerance_relaxation': False, 'training_quality': 'UNMEASURED',
        'whole_training_dram_gb_s': None, 'diagnostic_timing': True, 'evidence_sha256': evidence,
        'reader_source_sha256': {str(Path(__file__).resolve()): sha(Path(__file__))},
        'reader_resources': {'cpu_cores': sorted(os.sched_getaffinity(0)), 'math_threads': 4,
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'elapsed_seconds': time.monotonic() - start, 'cuda_initialized': False},
        'limits': ['Actual control order is used for first-observed differences; any candidate order differences are retained, not silently assumed equal.',
            'Module tensor hooks observe accumulated gradients; arithmetic node hooks observe branch gradients before accumulation.',
            'Higher precision covers only the first shared-incoming differing primitive, if present. No whole-model accuracy/quality conclusion.',
            'Synchronized instrumentation and freshcase1 allocator state may alter scheduling; no same-implementation repeatability qualification.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('job', type=Path)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    report = run(args.job.resolve())
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'output': str(args.output), 'sha256': sha(args.output), 'resources': report['reader_resources']}))
