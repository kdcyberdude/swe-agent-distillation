"""Read-only stdlib interpretation of the frozen three4090 operation trace."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LINEAR_NAMES = ('attention.q_proj.base_layer', 'attention.k_proj', 'attention.v_proj.base_layer',
                'attention.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')


def interpret_rank(result):
    operations = result['operations']
    by_name = {row['operation']: row for row in operations}
    if len(by_name) != len(operations):
        raise ValueError('Duplicate operation receipt')
    expected_rows = result['full_first_layer_prefix_tokens']
    candidates = []
    for operation in LINEAR_NAMES:
        name = 'layer_00.' + operation
        incoming, outgoing = by_name.get(name+'.input'), by_name.get(name+'.output')
        if incoming is None or outgoing is None:
            raise ValueError(f'Missing first-layer linear boundary: {name}')
        if incoming['captured_rows'] != expected_rows or outgoing['captured_rows'] != expected_rows:
            raise ValueError(f'Linear shared-prefix coverage incomplete: {name}')
        if incoming['changed_values'] == 0 and outgoing['changed_values'] > 0:
            candidates.append({'operation': name,
                'shared_input_exact': True,
                'call_shapes_differ': outgoing['full_call_shapes'] != outgoing['midpoint_call_shapes'],
                'full_call_shapes': outgoing['full_call_shapes'],
                'midpoint_call_shapes': outgoing['midpoint_call_shapes'],
                'first_changed_token_position': outgoing['first_changed_token_position'],
                'output_mean_abs': outgoing['mean_abs'], 'output_max_abs': outgoing['max_abs'],
                'output_changed_values': outgoing['changed_values'],
                'scope': 'Native dense row-wise linear boundary; appended rows may change kernel dispatch, not causal input values'})
    candidates.sort(key=lambda row: next(i for i, item in enumerate(operations)
                                       if item['operation'] == row['operation']+'.output'))
    qkv = [by_name.get('layer_00.attention.'+name+'.output')
           for name in ('q_norm', 'k_norm', 'v_norm')]
    before_o = by_name.get('layer_00.attention.o_proj.input')
    attention_interval = bool(all(row is not None and row['changed_values'] == 0 for row in qkv)
                              and before_o is not None and before_o['changed_values'] > 0)
    reference = result.get('offload_forward_reference_errors')
    if reference is None:
        raise ValueError('Missing six-rank forward reference comparison')
    reference_exact = all(reference[label]['exact_equal'] and reference[label]['max_abs'] == 0
                          for label in ('full', 'midpoint'))
    return {'rank': result['rank'], 'six_rank_reference_exact': reference_exact,
            'six_rank_reference_errors': reference,
            'earliest_captured_divergence': result['earliest_captured_divergence'],
            'native_linear_exact_input_changed_output': candidates,
            'normalized_QKV_exact_then_pre_o_projection_changed': attention_interval,
            'uncaptured_interval_if_attention_candidate':
                'Rotary application, KV sharing/storage, and efficient attention; this trace does not isolate them individually.'
                if attention_interval else None,
            'causal_operator_inference_admitted': reference_exact,
            'policy_numerical_qualified': False}


def read_run(run_dir, root=ROOT):
    manifest_path = run_dir/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    request = manifest['resource_request']
    if manifest['id'] != 'NATURAL17OPERATIONTRACEWORLD3V1' or request['physical_gpu_indices'] != [2, 3, 4]:
        raise ValueError('Expected frozen three4090 run')
    if manifest['optimizer_steps'] != 0:
        raise ValueError('This numerical diagnostic cannot have optimizer steps')
    for relative, digest in manifest['source_sha256'].items():
        path = root/relative
        if path.name == 'model.safetensors':
            raise ValueError('This readout never rehashes the full model')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Frozen source changed: {relative}')
    rows, raw_hashes = [], {}
    for rank in range(3):
        path = run_dir/f'rank_{rank}_result.json'
        result = json.loads(path.read_text())
        if (result['rank'] != rank or result['uuid'] != request['gpu_uuids'][rank]
                or result['status'] != 'paired_operation_trace_complete'
                or result['optimizer_steps'] != 0 or result['policy_arithmetic_changed'] is not False
                or result['source_sha256'] != manifest['source_sha256']
                or result['thresholds_unchanged'] != {'mean_abs': .02, 'max_abs': .1}):
            raise ValueError(f'Rank identity, operation scope, or fixed thresholds differ: {rank}')
        rows.append(interpret_rank(result))
        raw_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'kind': 'world3_operation_trace_readout_v1',
            'manifest_path': str(manifest_path),
            'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'raw_sha256': raw_hashes, 'ranks': rows,
            'all_three_reference_exact': all(row['six_rank_reference_exact'] for row in rows),
            'policy_numerical_qualified': False, 'optimizer_steps': 0,
            'scope': 'Inference from observed paired native boundaries; no operator math change or GPU execution.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = read_run(args.run_dir)
    encoded = json.dumps(result, indent=2) + '\n'
    if args.output:
        with args.output.open('x') as stream:
            stream.write(encoded)
    else:
        print(encoded, end='')


if __name__ == '__main__':
    main()
