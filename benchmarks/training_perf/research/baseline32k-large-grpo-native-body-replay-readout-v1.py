"""Closed actual native replay scalar readout; never launches or monitors work."""
import argparse
from pathlib import Path

runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v1')
JOB = runtime.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-retained-first-token-native-body-replay-v1'
OUTPUT = runtime.HERE/'baseline32k-large-grpo-native-body-replay-readout-v1.json'

def closed_readout():
    receipt = runtime.read(JOB/'receipt.json')
    runtime.require(receipt.get('finished_utc') and type(receipt.get('exit_code')) is int,
        'Real closed queue receipt required before any runtime payload read')
    fixture = runtime.check_fixture(runtime.read(runtime.FIXTURE))
    launch = runtime.read(JOB/'launch.json')
    worker = JOB/'worker'
    value = dict(scope='Closed detached prefix diagnostic, no earned rollout or learner qualification.',
        queue_receipt=dict(path=str(JOB/'receipt.json'),sha256=runtime.sha(JOB/'receipt.json')),
        actual_started_UTC=launch['started_utc'],actual_finished_UTC=receipt['finished_utc'],
        actual_seconds=receipt.get('wall_seconds'),actual_exit_code=receipt['exit_code'],
        actual_operation=fixture['operation'],source_evidence=fixture['underlying_evidence'],
        native_q=None,raw_head_hash_matches_historical=None,historical_q_reproduced=None,
        native_hidden_vs_learner=None,actor_hidden_historically_available=False,
        original_q_gates_unchanged=True,new_rollouts=0,backward_steps=0,gradient_AVG_executed=False,
        optimizer_steps=0,complete_cycles=0,MFU=None,learner_numerical_qualified=False,
        training_quality_qualified=False,checked_at_UTC=runtime.utc())
    path = worker/'native-body-witness.json'
    if path.exists():
        witness = runtime.read(path)
        runtime.require(witness['action_position'] == 1610 and witness['prediction_position'] == 1609
            and witness['token_id'] == 100 and witness['represented_prefix_sha256'] == fixture['prompt_sha256'],
            'Actual retained native witness correspondence')
        terminal = runtime.terminal(witness,fixture)
        value.update(native_q=witness['native_q'],historical_q_reproduced=terminal['historical_q_reproduced'],
            historical_q_abs_error=terminal['historical_q_abs_error'],
            raw_head_hash_matches_historical=None,
            hash_comparison_scope_correction=dict(comparison_valid=False,
                actual_new_hash_scope='Native tied-head raw BF16 output BEFORE softcap.',
                historical_hash_scope='Native sampler BF16 logits AFTER softcap, before neutral sampling.',
                invalid_runtime_comparison_retained=terminal['old_raw_head_hash_matches'],
                original_CURRENT_source=dict(path=str(runtime.ROOT/'grpo_workstation_lab/adapters/native_current_head_capture_v1.py'),
                    sha256=runtime.sha(runtime.ROOT/'grpo_workstation_lab/adapters/native_current_head_capture_v1.py')),
                postsoftcap_tensor_hash_not_retained=True,no_rerun_only_for_hash=True),
            native_hidden_vs_learner={key:witness[key] for key in ('BF16_hidden_sha256',
                'learner_hidden_relative_L2','learner_hidden_max_abs','learner_hidden_equal_elements')},
            native_body_witness=dict(path=str(path),sha256=runtime.sha(path)),
            next_conditional_decision=('Historical scalar reproduced: compare retained native and learner hidden; '
                'body-localization evidence, no gradient qualification.' if terminal['historical_q_reproduced'] else
                'Historical scalar not reproduced: preserve native cold-cache counterfactual and inspect actual '
                'cache/chunk/config correspondence before assigning a historical actor-body cause.'))
    failure = worker/'failure.json'
    if failure.exists():
        data = runtime.read(failure)
        value['runtime_failure'] = dict(path=str(failure),sha256=runtime.sha(failure),
            error_type=data.get('error_type'),error=data.get('error'))
    value['teardown_evidence'] = dict(path=str(worker/'observer-teardown.json'),
        sha256=runtime.sha(worker/'observer-teardown.json')) if (worker/'observer-teardown.json').exists() else None
    return value

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--closed-readout',action='store_true');args = parser.parse_args()
    if not args.closed_readout:
        print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        value = closed_readout();runtime.write(OUTPUT,value)
        print(runtime.json.dumps(dict(output=str(OUTPUT),sha256=runtime.sha(OUTPUT),native_q=value['native_q'],
            historical_q_reproduced=value['historical_q_reproduced'],actual_exit_code=value['actual_exit_code'])))
