"""CPU-only, create-only coordinate audit of retained BF16 q-norm incoming VJPs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import struct
import time

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor(path, key):
    with path.open('rb') as stream:
        count = struct.unpack('<Q', stream.read(8))[0]
        header = json.loads(stream.read(count))
    entry = header[key]
    assert entry['dtype'] == 'BF16'
    return np.memmap(path, mode='r', dtype='<u2', offset=8 + count + entry['data_offsets'][0],
                     shape=tuple(entry['shape']))


def values(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def ordered(bits):
    bits = bits.astype(np.int32)
    return np.where(bits & 32768, 32768 - (bits & 32767), bits + 32768)


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--readout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.readout.read_text())
    manifest = json.loads((args.job / 'job.json').read_text())
    key = 'module.layer5.attention.q_norm.call0.gY'
    results = []
    for summary in source['rank_results']:
        rank, tokens = summary['rank'], summary['tokens']
        paths = [args.job / f'worker/{mode}/rank{rank}.backward.safetensors'
                 for mode in ('control', 'candidate')]
        a, b = [tensor(path, key)[0] for path in paths]
        assert a.shape == b.shape == (tokens, 32, 512)
        coordinates, row_error, row_reference = [], [], []
        array_hashes = [hashlib.sha256(), hashlib.sha256()]
        for begin in range(0, tokens, 32):
            aa, bb = np.asarray(a[begin:begin + 32]), np.asarray(b[begin:begin + 32])
            for h, bits in zip(array_hashes, (aa, bb)):
                h.update(memoryview(bits))
            x, y = values(aa), values(bb)
            delta = y - x
            row_error.extend(np.sqrt(np.mean(delta * delta, axis=(1, 2))).tolist())
            row_reference.extend(np.sqrt(np.mean(x * x, axis=(1, 2))).tolist())
            for row, head, dim in np.argwhere(aa != bb):
                av, bv = int(aa[row, head, dim]), int(bb[row, head, dim])
                coordinates.append({'token': begin + int(row), 'head': int(head), 'dim': int(dim),
                    'control_bits_hex': f'{av:04x}', 'candidate_bits_hex': f'{bv:04x}',
                    'control': float(x[row, head, dim]), 'candidate': float(y[row, head, dim]),
                    'ulp_steps': abs(int(ordered(np.array(av))) - int(ordered(np.array(bv))))})
        count = len(coordinates)
        expected = summary['first_observed_different_gradient']
        assert count == (0 if expected is None else expected['metrics']['unequal_elements'])
        row_error, row_reference = np.array(row_error), np.array(row_reference)
        ratios = np.divide(row_error, row_reference, out=np.zeros_like(row_error), where=row_reference != 0)
        ulps = np.array([c['ulp_steps'] for c in coordinates], dtype=np.int32)
        assert all(c['token'] >= 1024 for c in coordinates)
        relative = math.sqrt(float(np.sum(row_error ** 2) / np.sum(row_reference ** 2)))
        if expected:
            assert math.isclose(relative, expected['metrics']['relative_l2'], rel_tol=1e-9)
        chunk_counts = [sum(i * 1024 <= c['token'] < min(tokens, (i + 1) * 1024)
                            for c in coordinates) for i in range(math.ceil(tokens / 1024))]
        results.append({'rank': rank, 'tokens': tokens, 'shape': [1, tokens, 32, 512],
            'array_sha256': {mode: h.hexdigest() for mode, h in zip(('control', 'candidate'), array_hashes)},
            'unequal_elements': count, 'unequal_fraction': count / a.size,
            'raw_bits_not_accuracy_gate': True, 'first_1024_tokens_exact': True,
            'per_chunk_unequal_elements': chunk_counts, 'relative_l2': relative,
            'max_row_rmse_over_row_rms': float(ratios.max()),
            'row_rmse_over_row_rms_percentiles': dict(zip(('p50', 'p95', 'p99'),
                np.quantile(ratios, (.5, .95, .99)).tolist())),
            'unequal_ulp_steps_histogram': {str(int(u)): int((ulps == u).sum()) for u in np.unique(ulps)},
            'coordinates': coordinates,
            'original_array_file_sha256': {mode: json.loads((args.job / f'worker/{mode}/rank{rank}.backward.json').read_text())['array_sha256']
                for mode in ('control', 'candidate')}})
        del a, b
    citations = {}
    names = ('gemma_tiled_efficient_training_v8.py', 'gemma_tiled_efficient_training_v4.py',
             'qat_chunked_activations_policy_v1.py', 'qat_actor_eager_native_norm_forward_v2.py',
             'modeling_gemma4.py', 'sft31_layer_owner_backward_trace_v1.py')
    for path, sha in manifest['source_sha256'].items():
        if Path(path).name in names:
            archived = args.job / 'sources' / sha
            assert digest(archived) == sha
            citations[path] = {'sha256': sha, 'archived': str(archived.resolve())}
    report = {'schema': 'sft31_attention_tail_coordinate_audit_v1', 'source_readout': str(args.readout.resolve()),
        'source_readout_sha256': digest(args.readout), 'job_manifest_sha256': digest(args.job / 'job.json'),
        'source_sha256': citations, 'rank_results': results, 'training_quality': 'UNMEASURED',
        'arithmetic_accuracy': 'UNMEASURED_NO_COMMON_HIGH_PRECISION_REFERENCE',
        'cause': 'UNPROVEN', 'original_gate_changed': False,
        'limits': ['CPU-contiguous saved arrays cannot reveal live gradient strides/pointers.',
                   'Mismatch sizes or BF16 ULP steps do not establish accuracy or convergence.',
                   'First observed Tensor hook is after RoPE and attention reverse; intermediate gradients were not captured.'],
        'reader_sha256': digest(Path(__file__)), 'resources': {'cpu_affinity': sorted(__import__('os').sched_getaffinity(0)),
            'elapsed_seconds': time.monotonic() - start, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'cuda_imported': False}}
    assert report['resources']['peak_rss_bytes'] <= 2 * 1024 ** 3
    assert report['resources']['elapsed_seconds'] <= 120
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'output': str(args.output), 'unequal': [r['unequal_elements'] for r in results],
                      'ulp_histograms': [r['unequal_ulp_steps_histogram'] for r in results], 'resources': report['resources']}))


if __name__ == '__main__':
    main()
