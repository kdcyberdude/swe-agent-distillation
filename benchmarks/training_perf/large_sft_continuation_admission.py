"""CPU admission for one sustained run after prospective continuation validation."""
import argparse
import json
from pathlib import Path

try:
    from . import large_sft_continuation_readout as continuation
    from . import large_sft_run as runner
except ImportError:
    import large_sft_continuation_readout as continuation
    import large_sft_run as runner

require = continuation.quality.require


def authorize(numerical, comparison):
    require(numerical['schema'] == 'large_sft_same_state_numerical_admission_review_v1'
        and numerical['all_targeted_operation_gates_passed']
        and numerical['same_state_comparison']['passed']
        and numerical['same_state_comparison']['norm_relative_difference'] <= .05
        and numerical['retained_historical_pilot']['original_trajectory_screen_passed'] is False
        and numerical['retained_historical_pilot']['heldout_passed'] is True
        and numerical['admit_two_bounded_continuations'] and numerical['rationale'].strip(),
        'Reviewed same-state numerical evidence and retained historical failure required')
    require(len(numerical['cases']) == 4 and {(c['rank'],c['layer']) for c in numerical['cases']} == {(2,59),(3,10),(4,10),(5,7)},
        'All four predeclared outlier boundary checks required')
    for case in numerical['cases']:
        require(case['passed'] and case['full_forward_bit_comparison']['passed']
            and case['full_forward_bit_comparison']['different_BF16_bit_patterns'] == 0
            and set(case['comparisons']) == {'native','candidate'}
            and all(set(arm) == {'Y','gQ','gK','gV'} and all(m['passed']
                and m['significant_outlier_count'] == m['exact_zero_row_leakage_count'] == 0
                for m in arm.values()) for arm in case['comparisons'].values()),
            'Unchanged forward bits and outlier-free FP64 screens required')
    require(comparison['matched_identity_verified'] and comparison['genuine_updates'] == 1
        and comparison['initial_Adam_counter'] == 3 and comparison['final_Adam_counter'] == 4
        and comparison['original_three_update_gate_failure_unchanged']
        and comparison['training_screen_passed'] and comparison['heldout']['passed']
        and comparison['heldout']['policy'] == continuation.quality.POLICY
        and comparison['bounded_continuation_passed'], 'Fresh matched-state continuation must pass before sustained CUDA')


def verify(plan, plan_path, output):
    job = Path(plan['queue_directory'])
    queue, launch = (runner.read(job/name) for name in ('job.json','launch.json'))
    require(plan['mode'] == 'sustained' and plan['attention'] == 'native_pack'
        and plan['updates'] == 4 and plan['minimum_seconds'] == 600 and plan.get('quality_fixture')
        and plan['root_admission']['admitted'] and plan['plan_path'] == str(plan_path)
        and output.name == 'worker' and output.parent.resolve() == job.resolve()
        and queue['label'] == plan['job_label'] and queue['gpus'] == launch['gpus'] == list(range(6))
        and launch['job_sha256'] == runner.sha(job/'job.json')
        and launch['source_sha256'] == queue['source_sha256']
        and queue['source_sha256'].get(str(plan_path)) == runner.sha(plan_path),
        'Exact prospective sustained queue/plan join required')
    require(plan['source_sha256'].get(str(Path(__file__).resolve())) == runner.sha(__file__),
        'Prospective admission code must be pinned')
    for path,digest in plan['source_sha256'].items():
        require(queue['source_sha256'].get(path) == digest == runner.sha(path)
            and runner.sha(job/'sources'/digest) == digest, 'Prospective source/archive identity differs: '+path)
    numerical_record = plan['numerical_admission_review']
    require(plan['source_sha256'].get(numerical_record['path']) == numerical_record['sha256'], 'Pinned numerical review required')
    numerical = runner.read(job/'sources'/numerical_record['sha256'])
    for case in numerical['cases']:
        for path,digest in case['source_identities']['files'].items():
            require(plan['source_sha256'].get(path) == digest, 'Numerical provider differs from sustained runtime')
    runs = []
    for arm in ('native','native_pack'):
        expected = plan['continuation_admission'][arm]
        prior = Path(expected['job'])
        require(runner.sha(prior/'job.json') == expected['job_sha256']
            and runner.read(prior/'worker/launch.json')['plan_sha256'] == expected['plan_sha256'],
            'Exact expected continuation required; no waiting or substitution')
        runs.append(continuation.load_job(prior,arm))
    candidate = runs[1]['plan']
    for path,digest in candidate['source_sha256'].items():
        require(plan['source_sha256'].get(path) == digest, 'Continuation source or input differs from sustained')
    for key in ('checkpoint_identity','inputs','GPU_UUIDs','quality_fixture','continuation_policy'):
        require(candidate[key] == plan[key], 'Original sustained workload differs: '+key)
    a,b = (dict(value['operation']) for value in (candidate,plan))
    for key in ('optimizer_steps','minimum_training_seconds','initial_Adam_counter','final_Adam_counter'):
        a.pop(key,None);b.pop(key,None)
    require(a == b, 'Sustained workload differs beyond state origin and stopping schedule')
    comparison = continuation.compare(*runs)
    authorize(numerical,comparison)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan_path, output = args.plan.absolute(), args.output.absolute()
    plan = runner.read(plan_path)
    path = Path(plan['queue_directory'])/'prospective-quality-admission.json'
    require(not path.exists(), 'Preserve previous admission receipt')
    report = dict(schema='large_sft_prospective_sustained_admission_v1',passed=False,
        original_three_update_gate_failure_unchanged=True,broader_training_quality_qualified=False)
    try:
        report['fresh_continuation'] = verify(plan,plan_path,output)
        report['passed'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        with path.open('x') as stream:
            json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    runner.controller(plan_path,output)


if __name__ == '__main__':
    main()
