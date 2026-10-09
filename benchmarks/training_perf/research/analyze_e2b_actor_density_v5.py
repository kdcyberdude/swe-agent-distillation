"""Create-only CPU strengthening of V5 request bindings and score localization."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from analyze_e2b_actor_density_v4 import analyze, require, sha


def rpc(path, method):
    value = json.loads(path.read_text())
    require(value['method'] == method and hashlib.sha256(value['response_utf8'].encode()).hexdigest()
            == value['response_sha256'], 'RPC source/hash mismatch')
    return value, json.loads(value['response_utf8'])['results'][0]


def detailed(job):
    result = analyze(job)
    worker = job / 'worker'
    record = json.loads((worker / 'density-diagnostic.json').read_text())
    binding = []
    for item in record['distribution_witnesses']:
        key = item['mode'] + '-' + item['case']
        arm_raw, arm = rpc(worker / (key + '-arm.json'), 'e2b_begin_distribution_witness')
        take_raw, actual = rpc(worker / (key + '-sampler.json'), 'e2b_take_distribution_witness')
        sample = json.loads((worker / (key + '-sample.json')).read_text())
        response = json.loads(sample['response_utf8']); request = sample['request']
        external, internal = actual['engine_request_id'], actual['internal_engine_request_id']
        require(arm['armed'] and external == arm['engine_request_id'] == arm_raw['args'][0]
                == take_raw['args'][0] == response['id'] + '-0', 'External request binding mismatch')
        require(re.fullmatch(re.escape(external) + r'-[0-9a-f]{8}', internal), 'Internal request suffix mismatch')
        require(arm['worker_pid'] == actual['worker_pid'] and len(actual['steps']) <= arm['max_steps'],
                'Worker PID/step cap mismatch')
        require(actual['CUDA_VISIBLE_DEVICES'] == 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
                'Actor UUID mismatch')
        prompt_sha = hashlib.sha256(json.dumps(request['prompt'], separators=(',', ':')).encode()).hexdigest()
        require(prompt_sha == arm_raw['args'][1], 'Armed prompt differs from actual HTTP input')
        for step in actual['steps']:
            require(step['engine_request_id'] == internal and step['external_engine_request_id'] == external
                    and step['lora_alias'] == (None if item['mode'] == 'base' else request['model'])
                    and step['actual_sampling_seed'] == request['seed'],
                    'Actual request/alias/seed binding mismatch')
            require(step['lora_id'] == (None if item['mode'] == 'base' else 1), 'Actual adapter phase mismatch')
        binding.append({'mode': item['mode'], 'case': item['case'], 'external_request_id': external,
            'internal_request_id': internal, 'worker_pid': actual['worker_pid'], 'alias': request['model'],
            'actual_binding_verified': True, 'sample_finish_reason': response['choices'][0]['finish_reason'],
            'sample_stop_reason': response['choices'][0].get('stop_reason'),
            'sampler_legacy_available_steps': sum(s['legacy_capture_available'] for s in actual['steps']),
            'legacy_failure_retained': sorted(set(s['legacy_capture_error'] for s in actual['steps']
                                                   if not s['legacy_capture_available']))})
    resident_bindings = []
    for item in record['distribution_witnesses']:
        if item['mode'] != 'adapter':
            continue
        key = item['mode'] + '-' + item['case']
        raw, witness = rpc(worker / (key + '-resident.json'), 'e2b_resident_adapter_witness')
        require(witness in record['resident_witnesses'] and witness['adapter_sha256'] == raw['args'][1]
                and witness['adapter_id'] == raw['args'][2]
                and witness['worker_pid'] == item['witness']['worker_pid'], 'Resident RPC/export binding mismatch')
        resident_bindings.append({'case': item['case'], 'adapter_sha256': witness['adapter_sha256'],
            'worker_pid': witness['worker_pid'], 'source_binding_verified': True})
    coordinates = []
    for row in record['native']['rows']:
        actions = [i for i, flag in enumerate(row['action_mask']) if flag]
        require(actions == row['positions'], 'Native target position/mask mismatch')
        for j, position in enumerate(actions):
            generated = row['actor_generated_vs_native']['actor_raw_logprobs'][j]
            echo = row['actor_prompt_vs_native']['actor_raw_logprobs'][j]
            native = row['actor_generated_vs_native']['native_teacher_forced_logprobs'][j]
            require(native == row['actor_prompt_vs_native']['native_teacher_forced_logprobs'][j],
                    'Native vectors differ between comparisons')
            coordinates.append({'mode': row['mode'], 'case': row['case'], 'action_index': j,
                'target_position': position, 'predictor_position': position - 1,
                'token_id': row['input_ids'][position], 'actor_decode': generated, 'actor_prefill': echo,
                'native_teacher_forced': native, 'decode_vs_native_abs': abs(generated - native),
                'prefill_vs_native_abs': abs(echo - native), 'decode_vs_prefill_abs': abs(generated - echo),
                'decode_vs_native_probability_ratio': math.exp(generated - native),
                'prefill_vs_native_probability_ratio': math.exp(echo - native)})
    violations = [c for c in coordinates if max(c['decode_vs_native_abs'], c['prefill_vs_native_abs']) > .10]
    result.update({'kind': 'e2b_actual_actor_density_CPU_readout_v5', 'actual_request_bindings': binding,
        'resident_export_RPC_bindings': resident_bindings, 'action_coordinates': coordinates,
        'max_gate_violations': violations, 'mean_gate_passes_on_measured_rows': all(
            r['generated_mean'] <= .02 and r['prompt_mean'] <= .02 for r in result['density_checks']),
        'interpretation': {'decode_only_explanation_sufficient': False if any(
            c['prefill_vs_native_abs'] > .10 for c in violations) else None,
            'actual_actor_hidden_states_retained': False, 'first_body_difference_observed': False,
            'same_hidden_head_correspondence_measured': False,
            'next_discriminating_check': 'Capture actor actual BF16 final normalized hidden states and actual head weight hash for the fixed V5 echo input. Rescore the same states through native FP32 head, and compare first common body boundary without altering body math.',
            'scope': 'Sampler/resident successes remain separate from failed density. Existing native-only same-input head accuracy does not prove actor-body correspondence.'},
        'reader_sha256': sha(__file__)})
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('job', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); report = detailed(args.job.resolve())
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': report['status'], 'bindings': len(report['actual_request_bindings']),
        'max_violations': report['max_gate_violations']}))


if __name__ == '__main__':
    main()
