"""CPU-only reuse of same-ID native scores and retained V6 runtime evidence."""
import argparse
import hashlib
import json
from pathlib import Path

from e2b_actor_density_v6 import parse_response, comparisons, terminal_witness, validate_head_witness


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rpc(path):
    value = json.loads(path.read_text())
    assert hashlib.sha256(value['response_utf8'].encode()).hexdigest() == value['response_sha256']
    return json.loads(value['response_utf8'])['results'][0]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args(); worker = args.job / 'worker'
    queue = args.job.parent
    previous = queue / 'e2b_actual_actor_native_density_v5'
    body_job = queue / 'e2b_actual_actor_body_head_trace_v3'
    receipt = json.loads((args.job / 'receipt.json').read_text())
    launch = json.loads((args.job / 'launch.json').read_text())
    old_launch = json.loads((previous / 'launch.json').read_text())
    result = json.loads((worker / 'density-diagnostic.json').read_text())
    packet_path = Path(receipt['command'][receipt['command'].index('--packet') + 1])
    packet = json.loads(packet_path.read_text())
    sample_path = worker / 'base-ordinary_tool-sample.json'
    sample = json.loads(sample_path.read_text())
    assert hashlib.sha256(sample['response_utf8'].encode()).hexdigest() == sample['response_sha256']
    parsed = parse_response(sample['request'], json.loads(sample['response_utf8']))
    witness = rpc(worker / 'base-ordinary_tool-sampler.json')
    armed = rpc(worker / 'base-ordinary_tool-arm.json')
    head = validate_head_witness(rpc(worker / 'realized-head.json'), packet, armed['worker_pid'])
    terminal = terminal_witness(sample['request'], parsed, witness, armed)
    assert len(result['distribution_witnesses']) == 1
    assert result['distribution_witnesses'][0]['witness'] == witness
    assert result['distribution_witnesses'][0]['terminal'] == terminal
    cases = json.loads((previous / 'worker/actual-cases.json').read_text())
    native = json.loads((previous / 'worker/native.json').read_text())
    case, row = cases[0], native['rows'][0]
    ids = sample['request']['prompt'] + parsed['generated_token_ids']
    mask = [False] * len(sample['request']['prompt']) + [True] * len(parsed['generated_token_ids'])
    assert case['mode'] == row['mode'] == 'base' and case['case'] == row['case'] == 'ordinary_tool'
    assert ids == case['segment']['input_ids'] == row['input_ids']
    assert mask == case['segment']['action_mask'] == row['action_mask']
    assert [i for i, active in enumerate(mask) if active] == row['positions']
    assert native['arithmetic'] == packet['arithmetic']
    assert native['body_precision_flags'] == [False, True, True, True]
    common = ('e2b_grpo_native_v3.py', 'e2b_grpo_native_v2.py', 'e2b_fp32_head_autograd_v1.py',
              'e2b_stable_selected_logprob_v1.py', 'modeling_gemma4.py', 'config.json')
    common_pins = {p: digest for p, digest in launch['source_sha256'].items() if Path(p).name in common}
    assert all(old_launch['source_sha256'][p] == digest for p, digest in common_pins.items())
    scores = row['actor_generated_vs_native']['native_teacher_forced_logprobs']
    decoded = comparisons(parsed['raw_generated_logprobs'], scores)
    body = json.loads((body_job / 'worker/native-body.json').read_text())
    assert body['original_native_M32_outlier_logprob'] == scores[-1]
    index = max(range(len(scores)), key=lambda i: decoded['per_action_absolute_errors'][i])
    assert index == 31
    cleanup = result['stopped_owned_processes']
    final = result['final_resource_snapshot']
    assert all(all(o['type'] == 'G' and o['pid'] in {
        old['pid'] for old in result['baseline_resource_snapshot']['gpus'][i]['owners'] if old['type'] == 'G'}
        for o in final['gpus'][i]['owners']) for i in ('0', '2'))
    paths = [Path(__file__), packet_path, args.job / 'job.json', args.job / 'launch.json',
        args.job / 'receipt.json', worker / 'density-diagnostic.json', sample_path,
        worker / 'base-ordinary_tool-arm.json', worker / 'base-ordinary_tool-sampler.json', worker / 'realized-head.json',
        previous / 'launch.json', previous / 'worker/actual-cases.json', previous / 'worker/native.json',
        body_job / 'worker/native-body.json']
    readout = {'schema': 'e2b_actual_density_v6_retained_readout_v1',
        'status': 'FIRST_RETAINED_DECODED_CASE_REJECTED_UNCHANGED_MAX_GATE',
        'source_sha256': {str(p): sha(p) for p in paths}, 'common_native_source_pins': common_pins,
        'queue_failure': {'exit_code': receipt['exit_code'], 'error': result['error'],
            'offending_owner_identity_retained': False,
            'cause': 'UNRESOLVED: guard saved neither offending GPU snapshot nor PID/ancestry',
            'source_sampling_order': 'proc ancestry -> CPU affinity checks -> nvidia-smi -> generic assertion',
            'sampling_race': 'Possible; no retained evidence establishes it as the cause',
            'owned_cleanup': cleanup, 'selected_GPU_owners_clean_after_cleanup': True},
        'retained_case': {'mode': 'base', 'case': 'ordinary_tool', 'prompt_tokens': len(sample['request']['prompt']),
            'actions': len(scores), 'exact_original_native_input_ids_and_action_mask': True,
            'reused_native_scores': True, 'native_model_reloaded': False, 'decoded_vs_native': decoded,
            'worst_action': {'index': index, 'target_position': row['positions'][index],
                'predictor_position': row['positions'][index] - 1, 'token_id': ids[row['positions'][index]],
                'native_logprob': scores[index], 'actual_decoded_logprob': parsed['raw_generated_logprobs'][index],
                'previous_actual_prefill_logprob': body['actual_actor_echo_logprob'],
                'prefill_native_absolute_gap': abs(body['actual_actor_echo_logprob'] - scores[index])}},
        'earned_evidence': {'actual_neutral_sampler_steps': len(witness['steps']), 'terminal': terminal,
            'realized_FP32_head': head, 'adapter_requests_completed': 0, 'new_resident_adapter_witnesses': 0},
        'coverage': {'completed_decoded_cases': 1, 'planned_decoded_cases': 4, 'new_echo_cases': 0,
            'all_case_density_admission': False, 'quality_or_GRPO_update': 'UNMEASURED'},
        'unchanged_thresholds': packet['thresholds'],
        'next_discriminating_check': 'Actual cached-decode predictor121 body/head boundaries versus retained common native and actor-prefill; one base request only, no native reload or training'}
    with (args.job / 'retained-density-readout-v6.json').open('x') as stream:
        json.dump(readout, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'max_abs': decoded['max_abs_logprob_error'], 'mean_abs': decoded['mean_abs_logprob_error'],
        'foreign_owner': 'UNRESOLVED_NOT_RETAINED', 'status': readout['status']}))


if __name__ == '__main__': main()
