"""CPU-only typed binder hostile identity/seed/reward/protocol/cleanup proof."""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

import e2b_next_TRAIN_summary_projection_pending4_binder_resume_20261008 as binder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require = binder.require
    require(not args.output.exists() and os.sched_getaffinity(0) == {45}
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Fresh CPU45/noCUDA proof required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Typed binder proof110s')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    checks = []
    def passed(name, condition):
        require(condition, name); checks.append(name)
    def rejected(name, operation):
        try:
            operation()
        except (ValueError, RuntimeError, KeyError):
            checks.append(name)
        else:
            raise ValueError('Negative case passed: ' + name)
    prefix = binder.earned()
    binder.validate_typed(prefix)
    passed('actual_earned0_1_preserve_policy_records_distinct_epochs', len(prefix['records']) == len(prefix['epochs']) == 2)
    identity = {**prefix['epochs'][1]['actor_identity'], 'actor_worker_pid': max(
        epoch['actor_identity']['actor_worker_pid'] for epoch in prefix['epochs'])+1}
    with tempfile.TemporaryDirectory(prefix='e2b-pending4-typed-CPU-') as tmp:
        directory = Path(tmp)
        rows, observations, coverage = [], [], []
        template = binder.read(prefix['records'][0]['record']['path'])
        for index in binder.worker.PENDING:
            record = {key: template[key] for key in ('task_id', 'snapshot_sha256', 'policy_checkpoint',
                'policy_version', 'policy_base', 'policy_precision', 'base_checkpoint_sha256')}
            record.update(attempt_index=index, seed=731731+index, actor_identity=identity,
                cycle_id=prefix['logical_cycle_id'], reset_observed=True, tool_attempt=True,
                reward=0., reward_source='grader:CPU_parser_fixture_only',
                rollout_id='CPUfixture_rollout_'+str(index), environment_reset_id='CPUfixture_reset_'+str(index),
                segments=[{'input_ids': [1, 2], 'action_mask': [False, True], 'old_logprobs': [None, -1.], 'resum_segment_index': 0}],
                density_calls=[{'fixture_not_actual_density': True}], request_token_counts=[{'input_tokens': 1, 'output_tokens': 1}])
            path = directory / ('record'+str(index)+'.json')
            path.write_text(json.dumps(record))
            geometry = binder.worker.geometry(record, index, identity, prefix['logical_cycle_id'])
            rows.append({**geometry, 'record': {'path': str(path), 'sha256': binder.sha(path)}, 'actor_identity': identity})
            observations.append({'attempt_index': index, 'reward': 0., 'calls': 1, 'action_tokens': 1,
                'real_tool_grader_and_all_q_verified': True})  # Typed-field fixture, never an actual episode admission.
            coverage.append({'attempt_index': index, 'whole_projected_source_coverage_verified': True,
                'original_all_raw_character_contract_requalified': False})
        report = {'task_id': binder.worker.TASK, 'task_number': 7, 'summary_input_protocol': binder.worker.projection.CONTRACT,
            'earned_prefix': {'path': str(binder.worker.PREFIX), 'sha256': binder.worker.PREFIX_SHA},
            'common_policy': prefix['common_policy'], 'actor_identity': identity,
            'old_task5_records_reused': False, 'all6_qualified': False, 'optimizer_updates': None,
            'population_reward_variance': None, 'original_zero_variance_skip_required': False,
            'genuine_variance_observed': False, 'learner8192_guard_unchanged': True,
            'fresh_restore_verified': False, 'automatic_promotion': False,
            'fullcycle_or_quality_or_controlled_performance_qualified': False,
            'original_semantic_readout': {'owned_cleanup_verified': True, 'observations': observations},
            'records': rows, 'completed_indices': [2, 3, 4, 5], 'pending_indices': [], 'actual_real_rewards': [0.]*4,
            'summary_coverage': coverage, 'new_pending4_episodes_qualified': True,
            'status': 'NEW_PROTOCOL_PENDING4_REAL_EPISODES_CLOSED'}
        authority_path = directory / 'fixture_authority.json'
        authority_path.write_text(json.dumps(report))
        authority = {'path': str(authority_path), 'sha256': binder.sha(authority_path)}
        bound = binder.combine(prefix, report, authority)
        passed('typed_all6_zero_variance_preserves_original_skip_without_update', bound['completed_indices'] == list(range(6))
            and bound['population_reward_variance'] == 0 and bound['original_zero_variance_skip_required'] is True
            and bound['optimizer_admission'] is False and bound['optimizer_updates'] is None)
        for count in range(4):
            partial = copy.deepcopy(report)
            partial.update(records=rows[:count], completed_indices=[2,3,4,5][:count], pending_indices=[2,3,4,5][count:],
                actual_real_rewards=[0.]*count, summary_coverage=coverage[:count],
                new_pending4_episodes_qualified=False, status='NEW_PROTOCOL_PENDING4_FAILURE_RETAINED')
            partial['original_semantic_readout']['observations'] = observations[:count]
            typed = binder.combine(prefix, partial, authority)
            passed('failed_after_'+str(count)+'_retains_exact_original_prefix_no_variance',
                typed['completed_indices'] == list(range(count+2)) and typed['population_reward_variance'] is None
                and typed['original_zero_variance_skip_required'] is False and typed['all6_actual_records_qualified'] is False)
            partial['original_semantic_readout']['owned_cleanup_verified'] = False
            rejected('failed_after_'+str(count)+'_without_owned_cleanup_rejected', lambda partial=partial: binder.combine(prefix, partial, authority))
        for name, key, value in [('summary_protocol','summary_input_protocol','old_raw'),
            ('common_policy','common_policy',{}), ('invented_reward','actual_real_rewards',[0,0,1,0]),
            ('duplicated_index','completed_indices',[2,2,4,5]), ('false_K6','all6_qualified',True),
            ('guard_raise','learner8192_guard_unchanged',False), ('pre_admitted_optimizer','optimizer_updates',1),
            ('false_completion','new_pending4_episodes_qualified',False)]:
            bad = copy.deepcopy(report); bad[key] = value
            rejected(name+'_rejected', lambda bad=bad: binder.combine(prefix, bad, authority))
        for name, mutate in [('duplicate_epoch', lambda value: value['epochs'].append(copy.deepcopy(value['epochs'][1]))),
            ('duplicate_actor_PID', lambda value: value['epochs'][2]['actor_identity'].update(actor_worker_pid=value['epochs'][1]['actor_identity']['actor_worker_pid'])),
            ('different_epoch_protocol', lambda value: value['epochs'][2].update(summary_input_protocol='changed')),
            ('record_actor_relabel', lambda value: value['records'][2].update(actor_identity=value['epochs'][1]['actor_identity'])),
            ('typed_seed_drift', lambda value: value['records'][2].update(seed=731731)),
            ('typed_reward_drift', lambda value: value['records'][2].update(reward=1.)),
            ('duplicate_rollout', lambda value: value['records'][2].update(rollout_id=value['records'][1]['rollout_id']))]:
            bad = copy.deepcopy(bound); mutate(bad)
            rejected(name+'_rejected', lambda bad=bad: binder.validate_typed(bad))
    run = subprocess.run([sys.executable, binder.__file__], text=True, capture_output=True, check=True, timeout=20)
    passed('binder_default_off_without_actual_readout', json.loads(run.stdout)['GPU_HTTP_Docker_framework_calls'] == 0)
    passed('no_Torch_HTTP_GPU_Docker_services', 'torch' not in sys.modules)
    report = {'schema': 'e2b_pending4_typed_binder_CPU_proof_v1', 'status': 'PASS',
        'checks_passed': len(checks), 'checks': checks,
        'source_sha256': {str(path): binder.sha(path) for path in (Path(__file__), Path(binder.__file__),
            Path(binder.worker.__file__), Path(binder.reader.__file__), binder.worker.PREFIX)},
        'fixture_readout_flags_are_not_actual_rewards_or_density_or_cleanup_qualification': True,
        'actual_pending_episodes_or_K6_or_quality_qualified': False, 'GPU_HTTP_Docker_service_calls': 0,
        'CPU': {'wall_seconds': time.monotonic()-began, 'affinity': sorted(os.sched_getaffinity(0)),
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}}
    require(report['CPU']['wall_seconds'] <= 110 and report['CPU']['peak_RSS_bytes'] <= 2*2**30, 'CPU cap exceeded')
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': 'PASS', 'checks_passed': len(checks), 'CPU': report['CPU']}))


if __name__ == '__main__':
    main()
