import json
import threading
from types import SimpleNamespace

import pytest

import inference_adk_31b_native_parallel as native


def test_six_native_lanes_preserve_task_identity_and_stop_after_original_inputs(tmp_path):
    selected = [dict(number=i+1, instance_id='task'+str(i)) for i in range(6)]
    barrier = threading.Barrier(6); observed = []; lock = threading.Lock()
    def worker(task, seconds):
        with lock:
            observed.append((task.copy(), seconds))
        barrier.wait(timeout=5)
        return dict(status='complete', verification=dict(resolved=task['number'] % 2 == 0))
    config = dict(task_minutes=60, agent_profile='mini-swe', model='native31B')
    result = native.campaign(selected, config, tmp_path, worker)
    assert len(observed) == len(selected) and {t['number'] for t, _ in observed} == set(range(1, 7))
    assert all(0 < seconds <= 120 for _, seconds in observed)
    assert result['completed'] == 6 and result['resolved'] == 3 and result['actor_lanes'] == 6
    assert result['ADK_actor_executed'] and not result['sustained_50pct_qualified']
    assert not result['full_quality_qualified'] and not result['valid_10minute_workload']
    assert len((tmp_path/'progress.jsonl').read_text().splitlines()) == 6


def test_expired_deadline_never_dispatches_a_task(tmp_path):
    ticks = iter([0]+[121]*30)
    def worker(*args):
        raise AssertionError('A task must not start after the deadline')
    result = native.campaign([dict(number=21, instance_id='fastapi_5077')],
        dict(task_minutes=60, agent_profile='mini-swe', model='native31B'), tmp_path, worker,
        clock=lambda: next(ticks))
    assert result['attempted'] == 0 and result['budget_exhausted'] and not result['ADK_actor_executed']


@pytest.mark.parametrize('fault', ['original_status', 'evidence', 'gain', 'long_reply', 'source', None])
def test_admission_requires_the_explicit_preserved_failure_and_numerical_evidence(tmp_path, monkeypatch, fault):
    from gpu_queue import UUIDS
    from inference_adk_request_screen import sha
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', ','.join(UUIDS))
    proof = dict(independent_frozen_natural_history_evidence_passed=True, original_run_qualified=False,
        original_exit_code=1, conservative_gain=1.34, natural_reply_at_least512_tokens_observed=True, source_sha256={})
    if fault == 'original_status': proof['original_run_qualified'] = True
    if fault == 'evidence': proof['independent_frozen_natural_history_evidence_passed'] = False
    if fault == 'gain': proof['conservative_gain'] = 1.1
    if fault == 'long_reply': proof['natural_reply_at_least512_tokens_observed'] = False
    if fault == 'source':
        changed = tmp_path/'changed'; changed.write_text('modified')
        proof['source_sha256'][str(changed)] = '0'*64
    path = tmp_path/'proof.json'; path.write_text(json.dumps(proof))
    spec = dict(natural_pipeline_audit=str(path), natural_pipeline_audit_sha256=sha(path))
    class Boundary(Exception): pass
    def boundary(*a): raise Boundary
    monkeypatch.setattr(native.pipeline.policy.base, 'contract', boundary)
    with pytest.raises(Boundary if fault is None else ValueError):
        native.run(SimpleNamespace(output=tmp_path/'no_model'), spec)
