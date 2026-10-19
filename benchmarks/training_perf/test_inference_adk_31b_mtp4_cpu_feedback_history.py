from concurrent.futures import ThreadPoolExecutor
import copy
import json
import threading

import pytest

import inference_adk_31b_mtp4_cpu_feedback_history as controller


@pytest.mark.parametrize('failed', [False, True])
def test_all_three_phases_are_concurrent_and_private_bindings_restore(monkeypatch, failed):
    original = controller.base.configure, controller.base.screen, controller.history.PHASES
    def run(*args):
        assert controller.base.configure is controller.configure and controller.base.screen is controller.screen
        assert all(concurrent for _, concurrent in controller.history.PHASES)
        if failed: raise ValueError('original gate')
        return 'complete'
    monkeypatch.setattr(controller.base, 'run', run)
    if failed:
        with pytest.raises(ValueError): controller.run(None, {})
    else: assert controller.run(None, {}) == 'complete'
    assert (controller.base.configure, controller.base.screen, controller.history.PHASES) == original


def test_six_HTTP_requests_share_one_phase_RPC_without_serializing_calls(tmp_path):
    (tmp_path/'request_pipeline_mode.json').write_text(json.dumps(dict(phase='isolated6')))
    barrier, calls = threading.Barrier(6), []
    def post(port, route, payload):
        calls.append(route)
        if route == 'collective_rpc':
            return dict(results=[dict(rank=i, enabled=True, handler='MTP4CPUFeedbackHandler', pending_cpu_receives=0) for i in range(6)])
        barrier.wait(timeout=5)
        return 'reply'
    wrapper = controller.PhasePost(post, tmp_path)
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(lambda _:wrapper(1, 'v1/completions', {}), range(6))) == ['reply']*6
    assert calls.count('collective_rpc') == 1 and len(wrapper.changes) == 1


@pytest.mark.parametrize('missing_draft', [False, True])
def test_protocol_requires_draft_delivery_to_every_receiver(missing_draft):
    keys = ('cpu_sent','cpu_drafts_sent','native_sent','native_drafts_sent','native_received',
        'cpu_received','cpu_consumed','cpu_drafts_received','cpu_drafts_consumed')
    before = [dict(rank=i, counts=dict.fromkeys(keys, 0)) for i in range(6)]
    after = copy.deepcopy(before)
    after[5]['counts'].update(cpu_sent=7, cpu_drafts_sent=7)
    for row in after[:5]:
        for key in ('cpu_received','cpu_consumed','cpu_drafts_received','cpu_drafts_consumed'): row['counts'][key] = 7
    if missing_draft:
        after[2]['counts']['cpu_drafts_received'] -= 1
        with pytest.raises(AssertionError): controller.protocol(before, after)
    else: assert controller.protocol(before, after)['transfers'] == 7


def test_failed_frozen_gate_cannot_start_real_SWE_and_restores_post(tmp_path, monkeypatch):
    original = controller.history.post
    def screen(*args, **kwargs): raise ValueError('frozen gate')
    def actor(*args, **kwargs): raise AssertionError('unqualified native actor')
    monkeypatch.setattr(controller, 'SCREEN', screen)
    monkeypatch.setattr(controller.native, 'campaign', actor)
    with pytest.raises(ValueError): controller.screen([], {}, tmp_path, None, clock=lambda:1., spec={})
    assert controller.history.post is original


def test_cache_snapshot_keeps_exact_metadata_bytes_across_the_actor_boundary(tmp_path, monkeypatch):
    path = tmp_path/'kernel.best_config'
    data = b'{"XBLOCK": 2, "configs_hash": "original"}\n'
    path.write_bytes(data)
    monkeypatch.setattr(controller.base.cache, 'seed_rows', lambda spec:[dict(relative=path.name)])
    controller.cache_snapshot(tmp_path, tmp_path, 'before', {})
    row = json.loads((tmp_path/'cache_before.json').read_text())[0]
    assert row['original_text'].encode() == data and row['value'] == json.loads(data)
