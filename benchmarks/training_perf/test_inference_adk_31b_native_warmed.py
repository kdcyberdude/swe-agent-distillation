import threading

import inference_adk_31b_native_warmed as warmed


def test_unchanged_native_lanes_keep_original_identity_and_do_not_claim_a_short_window(tmp_path):
    barrier = threading.Barrier(6)
    tasks = [dict(number=i+1, instance_id='original'+str(i)) for i in range(6)]
    def worker(task, seconds):
        assert 0 < seconds <= 900
        barrier.wait(timeout=5)
        return dict(status='complete', verification=dict(resolved=True))
    result = warmed.campaign(tasks, dict(task_minutes=60, agent_profile='mini-swe', model='native31B'), tmp_path, worker)
    assert result['completed'] == result['resolved'] == 6
    assert {r['instance_id'] for r in result['assigned_tasks']} == {r['instance_id'] for r in tasks}
    assert result['post_warmup_measured_seconds'] == 0 and not result['valid_10minute_workload']


def test_expired_total_deadline_has_exact_post_warmup_window_and_no_late_task(tmp_path):
    ticks = iter([0]+[901]*30)
    def worker(*args): raise AssertionError('late task dispatch')
    result = warmed.campaign([dict(number=21, instance_id='fastapi_5077')],
        dict(task_minutes=60, agent_profile='mini-swe', model='native31B'), tmp_path, worker,
        clock=lambda: next(ticks))
    assert result['attempted'] == 0 and result['measured_start_monotonic'] == 300
    assert result['measured_end_monotonic'] == 900 and result['post_warmup_measured_seconds'] == 600
    assert result['budget_exhausted'] and not result['ADK_actor_executed'] and not result['valid_10minute_workload']
