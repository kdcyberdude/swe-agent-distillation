"""Independent CPU-only raw operand and head/body localization readout."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from sft31_attention_tail_audit_v1 import values


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor(path, key):
    with path.open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]; entry = json.loads(stream.read(size))[key]
    return np.memmap(path, mode='r', dtype={'BF16': '<u2', 'F32': '<f4'}[entry['dtype']],
        offset=8 + size + entry['data_offsets'][0], shape=tuple(entry['shape']))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args(); root = args.job / 'worker'
    report = json.loads((root / 'body-trace.json').read_text())
    witness = json.loads((root / 'actor-body-witness.json').read_text())
    actual = json.loads((root / 'actor-realized-head-before-guard.json').read_text())
    native = json.loads((root / 'native-body.json').read_text())
    actor_path, native_path = root / 'actor-body.safetensors', root / 'native-body.safetensors'
    assert report['status'] == 'BODY_HEAD_LOCALIZED_DIAGNOSTIC_ONLY'
    assert sha(actor_path) == witness['array_sha256'] and sha(native_path) == native['native_array_sha256']
    assert actual == witness['realized_configuration']
    assert sha(root / 'actor-realized-head-before-guard.json') == witness['realized_configuration_sha256']
    assert actual['realized_head_dtype'] == 'torch.float32'
    assert all(actual[k] == 'float32' for k in ('top_hf_head_dtype', 'text_hf_head_dtype', 'language_hf_head_dtype'))
    assert witness['head_weight_sha256'] == native['head_weight_sha256']
    for record in witness['records']:
        assert hashlib.sha256(memoryview(tensor(actor_path, record['name']))).hexdigest() == record['sha256']
    for name in ('layer0.input_norm.X', 'layer0.input_norm.W', 'final_norm.W'):
        assert np.array_equal(tensor(actor_path, name), tensor(native_path, name))
    for boundary in native['body_boundaries']:
        a, b = tensor(actor_path, boundary['name']), tensor(native_path, boundary['name'])
        assert int(np.sum(a != b)) == boundary['unequal_elements']
    a, b = [tensor(p, 'layer0.input_norm.Y') for p in (actor_path, native_path)]
    coordinates = [{'token': int(row), 'dim': int(dim), 'actor': float(values(a[row, dim])),
        'native': float(values(b[row, dim]))} for row, dim in np.argwhere(a != b)]
    assert len(coordinates) == 1
    echo = json.loads((root / 'fixed-echo.json').read_text())
    scores = json.loads(echo['response_utf8'])['choices'][0]['logprobs']['token_logprobs']
    assert scores[122] == native['actual_actor_echo_logprob']
    result = {'schema': 'e2b_actual_body_head_independent_readout_v3',
        'status': 'FIXED_PREFILL_HEAD_CORRESPONDENCE_SUPPORTED',
        'source_sha256': {str(p): sha(p) for p in (Path(__file__), args.job / 'receipt.json',
            root / 'body-trace.json', root / 'actor-body-witness.json', root / 'native-body.json', actor_path, native_path)},
        'realized_head': actual, 'all35_boundaries_verified': True, 'resident_head_weight_sha256': witness['head_weight_sha256'],
        'first_norm_difference': coordinates, 'same_actor_hidden_heads': native['same_actor_hidden_head_comparisons'],
        'native_M1_matches_retained_M32': native['native_M1_vs_retained_M32_abs'] == 0,
        'actor_FP32_prefill_outlier': scores[122], 'native_outlier': native['native_M1_outlier_logprob'],
        'single_outlier_gap': abs(scores[122] - native['native_M1_outlier_logprob']),
        'body_difference_is_not_automatic_error': True, 'unchanged_full_density_gates': {'mean': .02, 'max': .10},
        'full_density': 'UNMEASURED_NEW_REALIZED_FP32_ACTOR', 'training_quality': 'UNMEASURED',
        'cleanup_reported': report['stopped_owned_processes'], 'native_core_or_body_math_changed': False,
        'scope': 'Fixed123-ID prefill and identical represented actor-hidden/head weights only. Fresh decoded actions, adapters, ordinary/compacted density remain to be tested.'}
    with (args.job / 'body-head-localization-readout-v3.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'single_outlier_gap': result['single_outlier_gap'], 'first_norm_difference': coordinates}))


if __name__ == '__main__': main()
