"""Same actual represented BF16 Q/K/V: ideal and native-boundary FP64 references."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save_file

from e2b_actor_density_v1 import parse_response
from e2b_actor_density_v6 import terminal_witness, validate_head_witness
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from contraction_accuracy_probe import assess, rounded_bf16


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def rpc(path):
    document = json.loads(path.read_text())
    assert hashlib.sha256(document['response_utf8'].encode()).hexdigest() == document['response_sha256']
    return json.loads(document['response_utf8'])['results'][0]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args(); torch.set_num_threads(2)
    worker = args.job / 'worker'; record = json.loads((worker / 'decode-trace.json').read_text())
    receipt = json.loads((args.job / 'receipt.json').read_text()); assert receipt['exit_code'] == 0
    assert record['status'] == 'CAPTURE_COMPLETE_DENSITY_GATE_RETAINED'
    manifest = json.loads((args.job / 'job.json').read_text()); launch = json.loads((args.job / 'launch.json').read_text())
    assert manifest['source_sha256'] == launch['source_sha256']
    for digest in set(manifest['source_sha256'].values()): assert sha(args.job / 'sources' / digest) == digest
    packet_path = Path(receipt['command'][receipt['command'].index('--packet') + 1]); packet = json.loads(packet_path.read_text())
    raw = json.loads((worker / 'sample.json').read_text()); assert raw['request'] == packet['request']
    parsed = parse_response(raw['request'], json.loads(raw['response_utf8']))
    assert parsed['generated_token_ids'] == packet['expected_generated_ids']
    witness = rpc(worker / 'body-witness.json'); arm = rpc(worker / 'sampler-arm.json')
    assert witness['worker_pid'] == arm['worker_pid'] and witness == record['body_witness']
    assert terminal_witness(raw['request'], parsed, rpc(worker / 'sampler.json'), arm) == record['terminal']
    head = validate_head_witness(rpc(worker / 'realized-head.json'), packet['original_packet'], arm['worker_pid'])
    assert head == witness['realized_configuration']
    assert witness['calls'] == [{'committed_outputs': i, 'seq_len': 91 + i} for i in range(32)]
    arrays_path = Path(witness['array_path']); assert sha(arrays_path) == witness['array_sha256']
    arrays = load_file(str(arrays_path), device='cpu')
    for name, value in arrays.items():
        assert hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() == witness['tensor_sha256'][name]
    q, k, v = arrays['Q16'].transpose(0, 1).double(), arrays['K16'].permute(1, 0, 2).double(), arrays['V16'].permute(1, 0, 2).double()
    assert q.shape == (8, 1, 256) and k.shape == v.shape == (1, 122, 256)
    scores = q @ k.transpose(-1, -2); probability = scores.softmax(-1)
    ideal = probability @ v; ideal_magnitude = probability @ v.abs()
    native_scores = rounded_bf16(scores).double(); native_probability = rounded_bf16(native_scores.softmax(-1)).double()
    native_reference = native_probability @ v; native_magnitude = native_probability @ v.abs()
    actor = arrays['actor_Y16'].transpose(0, 1); native = arrays['native_eager_Y16'].transpose(0, 1)
    metrics = {name: assess(reference, actual, magnitude, [121]) for name, reference, actual, magnitude in (
        ('actor_vs_ideal_FP64', ideal, actor, ideal_magnitude),
        ('native_eager_vs_ideal_FP64', ideal, native, ideal_magnitude),
        ('native_eager_vs_native_BF16_boundaries', native_reference, native, native_magnitude),
        ('ideal_BF16_rounding_floor', ideal, rounded_bf16(ideal), ideal_magnitude))}
    checks = []
    for h, d in ((0, 0), (7, 255), *[(r['index'][0], r['index'][2]) for r in metrics['actor_vs_ideal_FP64']['worst_by_budget_ratio'][:6]]):
        terms = [float(probability[h, 0, j] * v[0, j, d]) for j in range(122)]
        exact_sum = math.fsum(terms); error = abs(exact_sum - float(ideal[h, 0, d]))
        limit = 32 * 2**-52 * math.fsum(abs(x) for x in terms)
        assert error <= limit
        checks.append({'head': h, 'dim': d, 'fsum': exact_sum, 'FP64_dot_error': error, 'sum_bound': limit})
    trace_path = Path(witness['trace_path']); assert sha(trace_path) == witness['trace_sha256']
    events = json.loads(trace_path.read_text())['traceEvents']
    kernels = [{'name': e['name'], 'grid': e.get('args', {}).get('grid'), 'block': e.get('args', {}).get('block')}
        for e in events if e.get('cat') == 'kernel']
    assert any('kernel_unified_attention' in e['name'] for e in kernels)
    proof = args.job / 'layer0-attention-FP64-reference-v1.safetensors'
    assert not proof.exists()
    save_file({'scores64': scores, 'probability64': probability, 'ideal_Y64': ideal,
        'native_boundary_scores16': rounded_bf16(scores), 'native_boundary_P16': native_probability.to(torch.bfloat16),
        'native_boundary_Y64': native_reference}, str(proof))
    report = {'schema': 'e2b_layer0_attention_same_input_readout_v1', 'status': 'FORWARD_COMPONENT_ASSESSED_NO_PROMOTION',
        'source_sha256': {str(p): sha(p) for p in (Path(__file__), packet_path, Path(packet['plan']), args.job / 'job.json',
            args.job / 'receipt.json', worker / 'decode-trace.json', worker / 'body-witness.json', arrays_path, trace_path, proof)},
        'GPU_job_source_pins_verified': len(manifest['source_sha256']), 'metrics': metrics,
        'CPU_fsum_AV_checks': checks, 'actual_dispatch_kernels': kernels, 'actual_signature': witness['signature'],
        'actual_metadata': witness['metadata'], 'live_layouts': witness['live_layouts'],
        'sample_ID_terminal_binding_verified': True, 'same_actual_QKV_used_by_both': True,
        'causal_context_all122_positions': True, 'actual_current_KV_matches_cache121': True,
        'native_eager_execution': 'PhysicalGPU0 SM120; same mathematical operands, not a reconstruction of original full native GPU2 SM89 row',
        'native_ideal_reference_difference': 'Includes deliberate native BF16 score/P rounding; separate native-boundary gate diagnoses implementation arithmetic',
        'FP64_reference_scope': 'Represented post-RoPE inputs only; upstream projections/RoPE and backward are not assessed',
        'density_unchanged': record['decoded_vs_retained_native'], 'raw_identity_is_diagnostic_only': True,
        'backward_or_training_quality': 'UNMEASURED', 'wholebody_density_admission': False,
        'cleanup': record['stopped_owned_processes']}
    with (args.job / 'layer0-attention-readout-v1.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({name: {'pass': m['passes_prespecified_component_budget'], 'rRMSE': m['relative_rmse'],
        'element_violations': len(m['elementwise_violations']), 'row_violations': len(m['row_violation_coordinates'])} for name, m in metrics.items()}))


if __name__ == '__main__': main()
