import json
import threading
import time

import pytest

import inference_adk_31b_mtp4_lanes12 as candidate
from inference_31b_mtp4_choice_cache import seed


def test_original_campaign_runs_twelve_independent_lanes(tmp_path):
    barrier = threading.Barrier(12, timeout=5)
    seen = []
    def worker(task, remaining):
        seen.append(task['number'])
        assert 0 < remaining <= 60
        barrier.wait()
        return dict(status='complete', verification=dict(resolved=True))
    tasks = [dict(number=i+1, instance_id=f'fake{i}') for i in range(12)]
    config = dict(task_minutes=1, agent_profile='mini-swe', model='test')
    result = candidate.campaign(tasks, config, tmp_path, worker, clock=time.monotonic)
    assert result['actor_lanes'] == result['attempted'] == result['completed'] == result['resolved'] == 12
    assert sorted(seen) == list(range(1, 13))
    assert {r['lane'] for r in result['assigned_tasks']} == set(range(12))


def test_failed_cross_configuration_gate_stops_before_actors(tmp_path, monkeypatch):
    folder = tmp_path/'natural_pipeline'
    folder.mkdir()
    reference = tmp_path/'reference.json'
    reference.write_text(json.dumps(dict(responses=['control'])))
    (folder/'serial_before.json').write_text(json.dumps(dict(responses=['changed'])))
    monkeypatch.setattr(candidate, 'SCREEN', lambda *a, **k: dict(completed=True))
    def reject(left, right):
        assert left == ['control'] and right == ['changed']
        raise ValueError('original frozen gate')
    monkeypatch.setattr(candidate.history, 'frozen_match', reject)
    monkeypatch.setattr(candidate, 'campaign', lambda *a, **k: pytest.fail('actors admitted after numerical failure'))
    spec = dict(cache_pinned_frozen_reference=str(reference),
        cache_pinned_frozen_reference_sha256=candidate.hashlib.sha256(reference.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='original frozen gate'):
        candidate.screen([], {}, tmp_path, None, clock=lambda: 0, spec=spec)


def test_content_key_seeding_rejects_choice_changes(tmp_path):
    row = dict(relative='ab/content.best_config', value=dict(XBLOCK=64, configs_hash='original', time_taken_ms=1))
    seed(tmp_path, [row])
    path = tmp_path/row['relative']
    path.write_text(json.dumps(row['value'] | dict(time_taken_ms=2)))
    seed(tmp_path, [row])
    path.write_text(json.dumps(row['value'] | dict(XBLOCK=32)))
    with pytest.raises(ValueError, match='changed the validated'):
        seed(tmp_path, [row])


def test_seeding_cannot_escape_private_cache(tmp_path):
    with pytest.raises(ValueError, match='content-keyed'):
        seed(tmp_path, [dict(relative='../outside.best_config', value={})])
