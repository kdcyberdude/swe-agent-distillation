"""Verify retained chunk gradients/forward norm values bind to full Tensor hooks."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
from sft31_attention_tail_audit_v1 import digest, tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    start, results = time.monotonic(), []
    for rank in range(6):
        for mode in ('control', 'candidate'):
            path = args.job / f'worker/{mode}/rank{rank}.backward.safetensors'
            metadata_path = path.with_suffix('.json')
            metadata = json.loads(metadata_path.read_text())
            records = {r['key']: r for r in metadata['records']}
            stem = 'norm.layers.5.self_attn.q_norm'
            full_stem = 'module.layer5.attention.q_norm.call0'
            full_y, full_x = [tensor(path, full_stem + suffix) for suffix in ('.gY', '.gX_accumulated')]
            y_digest, x_digest = hashlib.sha256(), hashlib.sha256()
            chunk_layouts, offset, index = [], 0, 0
            while f'{stem}.call{index}' in records:
                prefix = f'{stem}.call{index}'
                x, y, gi, go = [tensor(path, prefix + suffix) for suffix in ('.X', '.Y', '.gI', '.gO')]
                count = x.shape[1]
                assert np.array_equal(full_y[:, offset:offset + count], go)
                assert np.array_equal(full_x[:, offset:offset + count], gi)
                x_digest.update(memoryview(x)); y_digest.update(memoryview(y))
                chunk_layouts.append(records[prefix]['input_layout'])
                offset += count; index += 1
                del x, y, gi, go
            assert offset == full_y.shape[1]
            assert x_digest.hexdigest() == records[full_stem]['input_sha256']
            assert y_digest.hexdigest() == records[full_stem]['output_sha256']
            results.append({'rank': rank, 'mode': mode, 'tokens': offset,
                'full_norm_gY_equals_concatenated_chunk_gO_raw_bytes': True,
                'full_norm_gX_equals_concatenated_chunk_gI_raw_bytes': True,
                'concatenated_actual_norm_X_matches_full_module_input_sha256': True,
                'concatenated_actual_norm_Y_matches_full_module_output_sha256': True,
                'chunk_input_layouts': chunk_layouts,
                'actual_norm_X_sha256': x_digest.hexdigest(), 'actual_norm_Y_sha256': y_digest.hexdigest(),
                'metadata_path': str(metadata_path.resolve()), 'metadata_sha256': digest(metadata_path)})
            del full_y, full_x
    resources = {'cpu_affinity': sorted(__import__('os').sched_getaffinity(0)),
        'elapsed_seconds': time.monotonic() - start,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'cuda_imported': False}
    assert resources['peak_rss_bytes'] <= 2 * 1024 ** 3 and resources['elapsed_seconds'] <= 120
    report = {'schema': 'sft31_attention_norm_route_verification_v1', 'job': str(args.job.resolve()),
        'reader_sha256': digest(Path(__file__)), 'helper_sha256': digest(Path(__file__).with_name('sft31_attention_tail_audit_v1.py')),
        'checks': results, 'resources': resources, 'arithmetic_accuracy': 'UNMEASURED',
        'training_quality': 'UNMEASURED',
        'limits': 'These checks bind retained values/gradient routing. They do not recover post-RoPE QKV, actual rotary factors, or live gradient strides.'}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'checks': len(results), 'resources': resources, 'output': str(args.output)}))


if __name__ == '__main__':
    main()
