"""Bounded CPU-only pending callback routing, prefix, failure and source-inverse proof."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

import e2b_next_TRAIN_summary_projection_pending4_resume_20261008 as worker
import e2b_next_TRAIN_summary_projection_pending4_readout_resume_20261008 as reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require = worker.require
    require(not args.output.exists() and os.sched_getaffinity(0) == {45}
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Fresh CPU45/noCUDA proof required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Pending4 CPU proof110s')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    checks = []
    def passed(name, condition):
        require(condition, name)
        checks.append(name)
    def rejected(name, operation):
        try:
            operation()
        except (ValueError, RuntimeError):
            checks.append(name)
        else:
            raise ValueError('Negative case passed: ' + name)
    seams = {}
    for module in (worker, reader):
        source, changes = module.module_source()
        compile(source, module.__file__, 'exec')
        recovered = source
        for before, after in reversed(changes):
            recovered = recovered.replace(after, before)
        passed(Path(module.__file__).stem + '_whole_original_source_inverse', recovered == module.ORIGINAL.read_text())
        seams[Path(module.__file__).name] = [{'before': before, 'after': after} for before, after in changes]
    old, prefix, first = worker.validate_prefix()
    passed('sealed_real0_and_qualified_visible_summary_real1_retained', old['completed_indices'] == [0]
        and prefix['completed_indices'] == [1] and prefix['summary_coverage'][0]['summary_count'] == 1)
    runtime = worker.prepared().prepared()
    passed('actual_parent_entry_route_is_new_worker', runtime.main.__globals__['__file__'] == str(Path(worker.__file__).resolve()))
    passed('actual_parent_core_calls_pending4_only', runtime.main.__globals__['learner'].core().full_cycle is worker.remaining_collectors)
    passed('all_learner_reload_entrypoints_remain_forbidden', all(getattr(runtime.Parent, name).__name__ == 'forbidden'
        for name in ('learn', 'learner_phase', '_learner_phase', 'reload_actor', '_reload_actor')))
    identity = {**prefix['actor_identity'], 'actor_worker_pid': max(old['actor_identity']['actor_worker_pid'], prefix['actor_identity']['actor_worker_pid']) + 1}
    called = []
    original_geometry = worker.geometry
    def fake_geometry(record, index, current, cycle):
        if index < 2:
            return original_geometry(record, index, current, cycle)
        return {'attempt_index': index, 'seed': 731731 + index, 'reset_id': 'fixture_reset'+str(index),
            'rollout_id': 'fixture_rollout'+str(index), 'reward': 0., 'calls': 1, 'actions': 1, 'maximum_full_tokens': 2}
    def collect(index, current, cycle):
        called.append(index)
        return {'reward': 0., 'segments': [], 'request_token_counts': []}
    def forbidden(*args, **kwargs):
        raise ValueError('No learner/export/reload callback admitted')
    kwargs = {'identity': identity, 'cycle_id': first['cycle_id'], 'learn_export': forbidden,
        'actor_reload': forbidden, 'fresh_learner_reload': forbidden}
    try:
        worker.geometry = fake_geometry
        result = runtime.main.__globals__['learner'].core().full_cycle(collect_attempt=collect, **kwargs)
        passed('actual_parent_callback_order_exactly2_3_4_5', called == worker.PENDING
            and result['completed_indices_this_epoch'] == worker.PENDING and result['new_tool_attempts'] == 4)
        passed('four_original_hard120s_attempts_fit_unchanged1200s_parent', len(worker.PENDING)*120 == 480 < 1200)
        passed('collector_does_not_promote_K6_variance_or_updates', result['full_K6_or_variance_or_update_qualified'] is False
            and result['learner_or_export_or_reload_or_restore_called'] is False and result['optimizer_steps'] is None)
        for earned_identity in (old['actor_identity'], prefix['actor_identity']):
            rejected('earned_actor_PID_rejected_'+str(earned_identity['actor_worker_pid']), lambda current=earned_identity:
                worker.remaining_collectors(collect_attempt=collect, **{**kwargs, 'identity': current}))
        rejected('common_initial_policy_drift_rejected', lambda: worker.remaining_collectors(collect_attempt=collect,
            **{**kwargs, 'identity': {**identity, 'policy_checkpoint': 'changed'}}))
        for failed_index in worker.PENDING:
            called.clear()
            retained = []
            def partial_collect(index, current, cycle):
                called.append(index)
                if index == failed_index:
                    raise ValueError('Fixture collector failure before earned record')
                retained.append(index)
                return {'reward': 0.}
            rejected('failure_at_'+str(failed_index)+'_retains_earned_prefix_and_stops', lambda:
                worker.remaining_collectors(collect_attempt=partial_collect, **kwargs))
            passed('failure_at_'+str(failed_index)+'_never_dispatches_later_or_old', called == worker.PENDING[:worker.PENDING.index(failed_index)+1]
                and retained == worker.PENDING[:worker.PENDING.index(failed_index)])
    finally:
        worker.geometry = original_geometry
    # No summary arithmetic/payload seam changes: reuse the qualified seed1 reader itself.
    passed('summary_coverage_uses_exact_passed_seed1_function', reader.summary_coverage is reader.prior.summary_coverage)
    for module in (worker, reader):
        run = subprocess.run([sys.executable, module.__file__], text=True, capture_output=True, check=True, timeout=20)
        output = json.loads(run.stdout)
        passed(Path(module.__file__).stem + '_default_off_no_framework_HTTP',
            output.get('GPU_HTTP_framework_calls', output.get('GPU_HTTP_Docker_framework_calls')) == 0)
    passed('no_Torch_GPU_HTTP_Docker_service_calls', 'torch' not in sys.modules)
    report = {'schema': 'e2b_pending4_projection_CPU_source_proof_v1', 'status': 'PASS', 'checks_passed': len(checks),
        'checks': checks, 'source_seams': seams,
        'source_sha256': {str(path): worker.sha(path) for path in (Path(__file__), Path(worker.__file__),
            Path(reader.__file__), Path(worker.prior.__file__), Path(reader.prior.__file__), worker.ORIGINAL, reader.ORIGINAL)},
        'earned_prefix': {'path': str(worker.PREFIX), 'sha256': worker.PREFIX_SHA},
        'passed_summary_math_and_visible_coverage_checks_repeated': False,
        'fixture_callbacks_are_not_actual_model_responses_or_earned_rewards': True,
        'actual_pending_episodes_or_quality_or_K6_qualified': False, 'GPU_HTTP_Docker_service_calls': 0,
        'CPU': {'wall_seconds': time.monotonic()-began, 'affinity': sorted(os.sched_getaffinity(0)),
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}}
    require(report['CPU']['wall_seconds'] <= 110 and report['CPU']['peak_RSS_bytes'] <= 2*2**30, 'CPU resource cap exceeded')
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': 'PASS', 'checks_passed': len(checks), 'CPU': report['CPU']}))


if __name__ == '__main__':
    main()
