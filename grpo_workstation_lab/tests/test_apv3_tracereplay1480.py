"""CPU-only ID, score, provenance and frozen-source gates for trace1480."""
import hashlib
import json
import math
import os
import threading
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
sys.path.insert(0, str(LAB / 'orchestration'))
import apv3_tracereplay1480 as actor
import apv3_tracereplay1480_monitor as monitor


def mock_output(ids, trace, scores):
    rows = [{token: SimpleNamespace(logprob=score)}
            for token, score in zip(trace, scores)]
    return SimpleNamespace(prompt_token_ids=ids, num_cached_tokens=0,
                           outputs=[SimpleNamespace(token_ids=trace[:], logprobs=rows)])


def test_148_archived_ids_scores_and_gap_rule():
    case = actor.replay.validate_capture()
    ids, trace = actor.frozen_ids(case)
    assert len(ids) == 1302 and len(trace) == 148 and trace[-1] == 3927
    assert actor.ids_digest(ids) == actor.PROMPT_SHA
    assert actor.ids_digest(trace) == actor.TRACE_SHA
    scores = case['server_scores'][:148].copy()
    scores[3] += 0.02
    scores[147] = actor.SERVER_SCORE
    score, selected = actor.response_selected_scores(mock_output(ids, trace, scores), ids, trace)
    assert score == scores[147] and selected == scores
    gaps = actor.gap_summary(selected, case['server_scores'][:148])
    assert gaps['first_index_above_0p01_nat'] == 3
    assert gaps['count_above_0p01_nat'] == 1
    assert gaps['signed_gap_nats_by_index'][3] == pytest.approx(0.02)
    assert gaps['absolute_gap_nats_by_index'][3] == pytest.approx(0.02)
    assert gaps['max_absolute_gap_nats'] == pytest.approx(0.02)
    assert gaps['mean_absolute_gap_nats'] == pytest.approx(0.02 / 148)
    assert gaps['target_signed_gap_nats'] == 0
    assert actor.classify(actor.SERVER_SCORE) == 'near_archive_far_from_onegen_cached_history_supported'
    assert actor.classify(actor.ONEGEN_SCORE) == 'near_onegen_far_from_archive_history_insufficient'
    assert actor.classify(-1.0) == 'third_or_ambiguous_unresolved'


def test_wrong_trace_rows_and_nonfinite_fail_closed():
    ids, trace = actor.frozen_ids(actor.replay.validate_capture())
    scores = [-1.5] * 148
    output = mock_output(ids, trace, scores)
    output.outputs[0].token_ids[20] = 999
    with pytest.raises(ValueError, match='replayed generated IDs'):
        actor.response_selected_scores(output, ids, trace)
    output = mock_output(ids, trace, scores)
    output.outputs[0].logprobs[147] = {}
    with pytest.raises(ValueError, match='missing at index 147'):
        actor.response_selected_scores(output, ids, trace)
    output = mock_output(ids, trace, scores)
    output.outputs[0].logprobs[0][trace[0]].logprob = math.nan
    with pytest.raises(ValueError, match='nonfinite at index 0'):
        actor.response_selected_scores(output, ids, trace)
    output = mock_output(ids[:-1] + [999], trace, scores)
    with pytest.raises(ValueError, match='input IDs'):
        actor.response_selected_scores(output, ids, trace)
    with pytest.raises(ValueError, match='nonfinite'):
        actor.gap_summary([math.inf] * 148, scores)


def test_frozen_controls_source_order_and_trace_length():
    manifest = actor.validate_manifest()
    plan = json.loads((actor.OUT / 'external_controls_plan.json').read_text())
    assert manifest['command'] == monitor.COMMAND
    assert plan['gpu_systemd_command'] == monitor.gpu_systemd_command(manifest)
    assert plan['monitor_command'] == monitor.MONITOR_COMMAND
    assert plan['telemetry_command'] == monitor.TELEMETRY_COMMAND
    assert plan['manifest_sha256'] == actor.sha(actor.MANIFEST)
    assert plan['monitor_source_sha256'] == actor.sha(monitor.__file__)
    assert manifest['resource_request']['timeout_seconds'] * 3 == 2700
    assert manifest['vllm_engine']['enable_trace_replay'] is True
    assert manifest['vllm_engine']['enable_lora'] is True
    assert manifest['adapter_request'] is None
    assert manifest['prompt_length'] == 1302 and manifest['trace_length'] == 148
    assert manifest['diagnostic_gap_threshold_nats'] == 0.01
    assert 'trace_decode_token_ids=trace' in Path(actor.__file__).read_text()
    assert 'max_tokens=148' in Path(actor.__file__).read_text()
    assert 'prompt_logprobs' not in Path(actor.__file__).read_text()
    assert 'lora_request' not in Path(actor.__file__).read_text()
    source = (LAB.parent / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/sampler.py').read_text()
    assert source.index('self.trace_replay_state.apply_trace(sampled, idx_mapping)') < source.index('compute_topk_scores(')
    assert source.index('sampled, processed_logits = self.sample(') < source.index('self.trace_replay_state.apply_trace(sampled, idx_mapping)')
    input_source = (LAB.parent / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/engine/input_processor.py').read_text()
    assert 'len(trace_token_ids), sampling_params.max_tokens' in input_source
    for name in ('vllm/v1/worker/gpu/sample/trace_replay.py',
                 'vllm/v1/engine/input_processor.py',
                 'vllm/v1/engine/output_processor.py',
                 'vllm/model_executor/models/gemma4_mm.py',
                 'vllm/lora/layers/logits_processor.py'):
        assert any(path.endswith(name) for path in manifest['code_sha256'])


def test_fast_terminal_result_requires_exact_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, 'OUT', tmp_path)
    monkeypatch.setattr(monitor, 'verify_launch', lambda: ('cmd', 123))
    (tmp_path / 'manifest.json').write_text('{}')
    uid = os.getuid()
    cgroup = f'/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{monitor.UNIT}'
    start = 100 * os.sysconf('SC_CLK_TCK')
    workers = {uuid: [{'pid': 200+i, 'start_ticks': start+i}]
               for i, uuid in enumerate(monitor.GPU_UUIDS)}
    class FakeSystem:
        active = True
        stopped = False
        def properties(self):
            return {'ActiveState': 'active' if self.active else 'inactive',
                    'InvocationID': 'inv1', 'ControlGroup': cgroup, 'MainPID': '123'}
        def main_identity(self, pid, group):
            return pid, start
        def health(self, group):
            return None
        def free_mib(self):
            return {0: 4096, 1: 4096, 5: 4096}
        def selected_workers(self, group):
            return workers
        def stop_exact(self, *args):
            self.stopped = True
    system = FakeSystem()
    instance = monitor.Monitor(system, now_ns=lambda: 101_000_000_000)
    assert instance.tick() is True
    receipt_path = tmp_path / 'monitor_receipts/workers.json'
    receipt = json.loads(receipt_path.read_text())
    assert receipt['workers'] == workers
    _, trace = actor.frozen_ids(actor.replay.validate_capture())
    scores = [-1.5] * 148
    result = {'experiment_id': 'APV3TRACEREPLAY1480',
              'status': 'one_archived_trace_replay_diagnostic_complete',
              'unit': monitor.UNIT, 'workers': workers,
              'branch': 'third_or_ambiguous_unresolved',
              'manifest_sha256': monitor.sha(tmp_path / 'manifest.json'),
              'worker_receipt_sha256': monitor.sha(receipt_path), 'invocation_id': 'inv1',
              'main_pid': 123, 'main_start_ticks': start, 'cgroup': cgroup,
              'request_count': 1, 'generated_token_count_discarded': 148,
              'forced_trace_not_behavior_sampling': True,
              'v2_model_runner_observed': True, 'trace_replay_enabled': True,
              'input_ids_sha256': actor.PROMPT_SHA, 'prompt_length': 1302,
              'trace_ids_sha256': actor.TRACE_SHA, 'trace_length': 148,
              'num_cached_tokens': 0,
              'prompt_plus_trace_ids_sha256': actor.FULL_SHA,
              'replayed_token_ids': trace, 'replayed_selected_raw_logprobs': scores,
              'replayed_selected_scores_sha256': actor.ids_digest(scores),
              'target_token_id': 3927, 'target_position': 1449,
              'api_selected_raw_generated_logprob': scores[147]}
    path = tmp_path / 'result.json'
    path.write_text(json.dumps(result))
    system.active = False  # Completion between 5-second ticks.
    assert instance.tick() is False and not system.stopped
    result['replayed_token_ids'][20] = 999
    path.write_text(json.dumps(result))
    with pytest.raises(RuntimeError, match='bound worker'):
        instance.tick()
    result['replayed_token_ids'][20] = trace[20]
    result['invocation_id'] = 'foreign'
    path.write_text(json.dumps(result))
    with pytest.raises(RuntimeError, match='bound worker'):
        instance.tick()
    receipt_path.unlink()
    with pytest.raises(RuntimeError, match='bound worker'):
        instance.tick()


@pytest.mark.parametrize('filename', ['result.json', 'first_error.json'])
def test_receipt_publication_is_atomic_and_no_overwrite(tmp_path, monkeypatch, filename):
    path = tmp_path / filename
    row = {'status': 'complete', 'values': list(range(148))}
    entered = threading.Event()
    release = threading.Event()
    failures = []
    real_link = os.link

    def paused_link(source, target):
        entered.set()
        if not release.wait(2):
            raise TimeoutError('test publication pause exceeded')
        return real_link(source, target)

    monkeypatch.setattr(actor.os, 'link', paused_link)
    def publish():
        try:
            actor.atomic_new_json(path, row)
        except BaseException as error:
            failures.append(error)
    thread = threading.Thread(target=publish)
    thread.start()
    try:
        assert entered.wait(2)
        assert not path.exists()  # The private temp has all bytes, final path absent.
        assert len(list(tmp_path.glob(f'.{filename}.*.tmp'))) == 1
    finally:
        release.set()
        thread.join(2)
    assert not thread.is_alive() and not failures
    assert json.loads(path.read_text()) == row
    assert not list(tmp_path.glob(f'.{filename}.*.tmp'))
    with pytest.raises(FileExistsError):
        actor.atomic_new_json(path, {'status': 'should_not_overwrite'})
    assert json.loads(path.read_text()) == row
    assert not list(tmp_path.glob(f'.{filename}.*.tmp'))
