"""Independent CPU decoder-boundary and same-hidden FP64 head readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import numpy as np

from analyze_e2b_body_trace_v3 import tensor
from e2b_actor_density_v1 import parse_response, comparisons
from e2b_actor_density_v6 import terminal_witness, validate_head_witness
from sft31_attention_tail_audit_v1 import values


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def rpc(path):
    record = json.loads(path.read_text())
    assert hashlib.sha256(record['response_utf8'].encode()).hexdigest() == record['response_sha256']
    return json.loads(record['response_utf8'])['results'][0]


def compare(actual, reference):
    assert actual.dtype == reference.dtype and actual.shape == reference.shape
    a, b = values(actual).astype(np.float64), values(reference).astype(np.float64)
    delta = a - b; norm = float(np.linalg.norm(b))
    return {'unequal_elements': int(np.count_nonzero(actual != reference)),
        'raw_bytes_exact': actual.tobytes() == reference.tobytes(),
        'relative_l2': float(np.linalg.norm(delta)) / norm if norm else None,
        'max_abs': float(np.abs(delta).max()), 'reference_RMS': float(np.sqrt(np.mean(b * b)))}


def selected_lp(raw, token):
    logits = np.tanh(raw.astype(np.float64) / 30.) * 30.
    peak = float(logits.max())
    return float(logits[token]) - peak - math.log(float(np.exp(logits - peak).sum(dtype=np.float64)))


def fp64_same_hidden_head(checkpoint, hidden, expected_weight_sha, actor_raw, token):
    started = time.monotonic()
    with checkpoint.open('rb') as stream:
        header_size = struct.unpack('<Q', stream.read(8))[0]
        entry = json.loads(stream.read(header_size))['model.language_model.embed_tokens.weight']
    assert entry['dtype'] == 'BF16' and entry['shape'] == [262144, 1536]
    weights = np.memmap(checkpoint, mode='r', dtype='<u2', offset=8 + header_size + entry['data_offsets'][0],
        shape=tuple(entry['shape']))
    x = values(hidden).astype(np.float64).reshape(1536)
    raw = np.empty(262144, dtype=np.float64); digest = hashlib.sha256()
    for begin in range(0, len(weights), 4096):
        bits = np.asarray(weights[begin:begin + 4096]); digest.update(memoryview(bits))
        raw[begin:begin + len(bits)] = values(bits).astype(np.float64) @ x
    assert digest.hexdigest() == expected_weight_sha
    errors = np.abs(actor_raw.astype(np.float64).reshape(-1) - raw)
    reference_lp = selected_lp(raw, token)
    return {'contract': 'Exact BF16 hidden/head represented values promoted to FP64, then FP64 softcap/logsoftmax; no full-model FP64 claim',
        'head_weight_sha256': digest.hexdigest(), 'max_raw_logit_error': float(errors.max()),
        'raw_logit_abs_error_percentiles': dict(zip(('p50', 'p95', 'p99'), np.quantile(errors, (.5, .95, .99)).tolist())),
        'actor_represented_raw_logits_FP64_nonlinear_logprob': selected_lp(actor_raw.reshape(-1), token),
        'same_hidden_FP64_head_logprob': reference_lp,
        'raw_dot_reference_is_not_exact_real_arithmetic': True,
        'CPU_reference_seconds': time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args(); worker = args.job / 'worker'; began = time.monotonic()
    report = json.loads((worker / 'decode-trace.json').read_text())
    receipt = json.loads((args.job / 'receipt.json').read_text())
    manifest = json.loads((args.job / 'job.json').read_text())
    launch = json.loads((args.job / 'launch.json').read_text())
    assert manifest['source_sha256'] == launch['source_sha256']
    for digest in set(manifest['source_sha256'].values()):
        assert sha(args.job / 'sources' / digest) == digest
    packet_path = Path(receipt['command'][receipt['command'].index('--packet') + 1])
    packet = json.loads(packet_path.read_text()); original = packet['original_packet']
    assert report['status'] == 'CAPTURE_COMPLETE_DENSITY_GATE_RETAINED' and receipt['exit_code'] == 0
    paths = [Path(__file__), args.job / 'job.json', args.job / 'receipt.json', args.job / 'launch.json',
        packet_path, worker / 'decode-trace.json', worker / 'sample.json', worker / 'sampler.json',
        worker / 'body-witness.json', worker / 'body-arm.json', worker / 'sampler-arm.json',
        worker / 'realized-head.json', worker / 'realized-head-after.json']
    raw_sample = json.loads((worker / 'sample.json').read_text()); response = json.loads(raw_sample['response_utf8'])
    assert hashlib.sha256(raw_sample['response_utf8'].encode()).hexdigest() == raw_sample['response_sha256']
    assert raw_sample['request'] == packet['request']
    parsed = parse_response(packet['request'], response)
    assert parsed['generated_token_ids'] == packet['expected_generated_ids']
    sampler, arm, body = rpc(worker / 'sampler.json'), rpc(worker / 'sampler-arm.json'), rpc(worker / 'body-witness.json')
    head = validate_head_witness(rpc(worker / 'realized-head.json'), original, arm['worker_pid'])
    after = validate_head_witness(rpc(worker / 'realized-head-after.json'), original, arm['worker_pid'])
    assert head == after == body['realized_configuration']
    assert body == report['body_witness'] and body['worker_pid'] == arm['worker_pid']
    assert terminal_witness(packet['request'], parsed, sampler, arm) == report['terminal']
    assert body['head_weight_sha256'] == packet['common_resident_head_sha256']
    assert body['calls'][0]['positions'] == list(range(91)) and len(body['calls']) == 32
    assert all(call['positions'] == [90 + i] and call['committed_outputs'] == i
        for i, call in enumerate(body['calls'][1:], start=1))
    actual_path = Path(body['array_path']); assert sha(actual_path) == body['array_sha256']
    paths.append(actual_path)
    for record in body['records']:
        assert hashlib.sha256(memoryview(tensor(actual_path, record['name']))).hexdigest() == record['sha256']
    native_path, prefill_path = Path(packet['retained_native_arrays']), Path(packet['retained_prefill_arrays'])
    for path in (native_path, prefill_path):
        assert sha(path) == packet['source_sha256'][str(path)]; paths.append(path)
    assert np.array_equal(tensor(actual_path, 'head.X'), tensor(actual_path, 'final_norm.Y'))
    ordered = ['layer0.input_norm.X', 'layer0.input_norm.Y'] + [f'layer{i}.Y' for i in range(35)] + ['final_norm.X', 'final_norm.Y']
    boundaries = []
    for name in ordered:
        a = tensor(actual_path, name)
        assert a.shape == (1, 1536)
        boundaries.append({'name': name, 'decode_vs_native_prefill': compare(a, tensor(native_path, name)[121:122]),
            'decode_vs_actor_prefill': compare(a, tensor(prefill_path, name)[121:122])})
    for name in ('layer0.input_norm.W', 'final_norm.W'):
        assert np.array_equal(tensor(actual_path, name), tensor(native_path, name))
        assert np.array_equal(tensor(actual_path, name), tensor(prefill_path, name))
    token = parsed['generated_token_ids'][-1]
    head_reference = fp64_same_hidden_head(Path(original['actor']['checkpoint_identity']['path']),
        tensor(actual_path, 'head.X'), body['head_weight_sha256'], tensor(actual_path, 'head.raw'), token)
    score = parsed['raw_generated_logprobs'][-1]
    head_reference.update(actual_sampler_logprob=score, absolute_selected_logprob_error=abs(score - head_reference['same_hidden_FP64_head_logprob']))
    head_reference['predeclared_max_error'] = .005
    head_reference['head_only_forward_gate_passed'] = head_reference['absolute_selected_logprob_error'] <= .005
    decoded = comparisons(parsed['raw_generated_logprobs'], packet['native_scores'])
    assert decoded == report['decoded_vs_retained_native']
    result = {'schema': 'e2b_actual_cached_decode_readout_v1', 'status': 'ACTUAL_CACHED_DECODE_LOCALIZED',
        'source_sha256': {str(path): sha(path) for path in paths}, 'body_boundaries': boundaries,
        'verified_GPU_job_source_pins': len(manifest['source_sha256']),
        'first_decode_vs_native_boundary_difference': next((r for r in boundaries if not r['decode_vs_native_prefill']['raw_bytes_exact']), None),
        'first_decode_vs_actor_prefill_boundary_difference': next((r for r in boundaries if not r['decode_vs_actor_prefill']['raw_bytes_exact']), None),
        'all35_one_row_callbacks_verified': True, 'input_position_and_sampler_terminal_verified': True,
        'realized_FP32_head': head, 'same_actual_hidden_head_reference': head_reference,
        'unchanged_density_gates': original['thresholds'], 'decoded_vs_native': decoded,
        'decoded_vs_original_V6': report['decoded_vs_original_V6'], 'native_model_reloaded': False,
        'raw_bits_do_not_determine_accuracy_or_quality': True, 'full_density_admission': False,
        'GRPO_or_quality': 'UNMEASURED', 'cleanup': report['stopped_owned_processes'],
        'CPU_reader_seconds': time.monotonic() - began,
        'scope': 'One common32-ID base decode sample; head own-input arithmetic accuracy is separate from full-model actor/native density and training quality'}
    with (args.job / 'cached-decode-readout-v1.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'first_body_boundary': result['first_decode_vs_native_boundary_difference'],
        'head_only': head_reference['head_only_forward_gate_passed'], 'density_max_abs': decoded['max_abs_logprob_error']}))


if __name__ == '__main__': main()
