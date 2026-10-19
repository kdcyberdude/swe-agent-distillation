import json

import pytest

import inference_adk_31b_cpu_feedback_history as controller


@pytest.mark.parametrize('failure', [False, True])
def test_private_bindings_restore_and_transport_changes_keep_all_phases_serial(tmp_path, monkeypatch, failure):
    source = tmp_path/'scheduler.py'
    source.write_text('# private\n')
    saved = controller.base.configure, controller.base.screen, controller.base.PHASES
    def run(*args):
        assert controller.base.PHASES == controller.PHASES
        assert not any(parallel for _, parallel in controller.PHASES)
        if failure:
            raise ValueError('original numerical gate')
        return 'done'
    monkeypatch.setattr(controller.base, 'run', run)
    spec = dict(cpu_feedback_module=str(source), cpu_feedback_module_sha256=controller.base.sha(source),
                scheduler_module=str(source))
    if failure:
        with pytest.raises(ValueError, match='original numerical gate'):
            controller.run(None, spec)
    else:
        assert controller.run(None, spec) == 'done'
    assert (controller.base.configure, controller.base.screen, controller.base.PHASES) == saved


def test_mode_switches_are_collective_and_counts_include_consumed_receives(tmp_path, monkeypatch):
    calls = []
    def post(port, endpoint, payload):
        calls.append((endpoint, payload))
        if endpoint == 'collective_rpc':
            enabled = payload['kwargs']['enabled']
            return dict(results=[dict(rank=i, enabled=enabled, pending_cpu_receives=0,
                counts=dict(cpu_sent=5 if i == 5 else 0,
                            cpu_received=5 if i != 5 else 0, cpu_consumed=5 if i != 5 else 0))
                for i in range(6)])
        return dict(ok=True)
    monkeypatch.setattr(controller.base, 'post', post)
    def screen(*args, **kwargs):
        for phase, _ in controller.PHASES:
            (tmp_path/'request_pipeline_mode.json').write_text(json.dumps(dict(phase=phase)))
            for _ in range(6):
                controller.base.post(123, 'v1/completions', {})
        return dict(completed=True)
    monkeypatch.setattr(controller, 'NATIVE_SCREEN', screen)
    assert controller.screen(None, None, tmp_path, None)['actual_feedback_counts_verified']
    assert controller.base.post is post
    changes = [payload['kwargs']['enabled'] for endpoint, payload in calls if endpoint == 'collective_rpc']
    assert changes == [False, True, False]
    assert len([1 for endpoint, _ in calls if endpoint == 'v1/completions']) == 18
