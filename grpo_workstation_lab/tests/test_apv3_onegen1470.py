"""CPU-only exact response and provenance gates for one generation 1470."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
sys.path.insert(0, str(LAB / 'orchestration'))
import apv3_onegen1470 as actor
import apv3_onegen1470_monitor as monitor


def mock_output(ids, value):
    row = {actor.TARGET_ID: SimpleNamespace(logprob=value)}
    return SimpleNamespace(prompt_token_ids=ids,
                           outputs=[SimpleNamespace(token_ids=[17], logprobs=[row])])


def test_exact_generated_score_mapping_and_fail_closed():
    case = actor.replay.validate_capture()
    ids = actor.frozen_ids(case)
    assert len(ids) == 1449 and case['generated'][147] == 3927
    assert actor.response_selected_score(mock_output(ids, actor.SERVER_SCORE), ids) == actor.SERVER_SCORE
    assert actor.classify(actor.SERVER_SCORE) == 'near_archived_server_natural_decode'
    assert actor.classify(actor.LEARNER_SCORE) == 'near_learner_prefix'
    assert actor.classify(-1.0) == 'neither_reference_unresolved'
    with pytest.raises(ValueError, match='IDs'):
        actor.response_selected_score(mock_output(ids[:-1] + [999], -1), ids)
    with pytest.raises(ValueError, match='missing'):
        actor.response_selected_score(
            SimpleNamespace(prompt_token_ids=ids,
                            outputs=[SimpleNamespace(token_ids=[17], logprobs=[{}])]), ids)
    with pytest.raises(ValueError, match='nonfinite'):
        actor.response_selected_score(mock_output(ids, math.nan), ids)
    with pytest.raises(ValueError, match='generated'):
        output = mock_output(ids, -1)
        output.outputs[0].token_ids = []
        actor.response_selected_score(output, ids)


def test_frozen_generation_command_and_controls():
    manifest = actor.validate_manifest()
    plan = json.loads((actor.OUT / 'external_controls_plan.json').read_text())
    assert manifest['command'] == monitor.COMMAND
    assert manifest['prompt_length'] == 1449
    for name in ('vllm/model_executor/models/gemma4_mm.py',
                 'vllm/lora/layers/logits_processor.py'):
        assert any(path.endswith(name) for path in manifest['code_sha256'])
    assert manifest['original_prefix_ids_sha256'] == actor.PROMPT_SHA
    assert 'logprob_token_ids=[TARGET_ID]' in Path(actor.__file__).read_text()
    assert 'prompt_logprobs' not in Path(actor.__file__).read_text()
    assert plan['gpu_systemd_command'] == monitor.gpu_systemd_command(manifest)
    assert plan['monitor_command'] == monitor.MONITOR_COMMAND
    assert plan['telemetry_command'] == monitor.TELEMETRY_COMMAND
    assert plan['manifest_sha256'] == actor.sha(actor.MANIFEST)
    assert plan['monitor_source_sha256'] == actor.sha(monitor.__file__)
    command = ' '.join(manifest['command'])
    assert all(term not in command for term in ('sitecustomize', 'HEAD147', 'ARMING',
                                                'PYTHONPATH', 'lora_request'))
    assert manifest['vllm_engine']['enable_lora'] is True
    assert manifest['vllm_engine']['max_lora_rank'] == 32
    assert 'lora_request' not in Path(actor.__file__).read_text()
    assert manifest['resource_request']['timeout_seconds'] * 3 == 2700


def test_actor_rejects_foreign_or_missing_worker_binding(tmp_path, monkeypatch):
    monkeypatch.setattr(actor, 'MANIFEST', tmp_path / 'manifest.json')
    command = monitor.COMMAND
    actor.MANIFEST.write_text(json.dumps({'command': command}))
    uid = os.getuid()
    cgroup = (f'/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/'
              'grpo-lab-apv3onegen1470.service')
    workers = {uuid: [{'pid': 200+i, 'start_ticks': 300+i}]
               for i, uuid in enumerate(actor.GPU_UUIDS)}
    row = {'unit': 'grpo-lab-apv3onegen1470.service', 'invocation_id': 'inv1',
           'main_pid': 123, 'main_start_ticks': 456, 'cgroup': cgroup,
           'command_sha256': hashlib.sha256(json.dumps(command, separators=(',', ':')).encode()).hexdigest(),
           'workers': workers}
    path = tmp_path / 'workers.json'
    path.write_text(json.dumps(row))
    digest = actor.sha(actor.MANIFEST)
    assert actor.verified_worker_binding(path, 'inv1', 123, 456,
                                         [f'0::{cgroup}'], digest) == row
    for changed in ({**row, 'invocation_id': 'foreign'},
                    {**row, 'workers': {**workers, actor.GPU_UUIDS[0]: []}}):
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match='binding'):
            actor.verified_worker_binding(path, 'inv1', 123, 456,
                                          [f'0::{cgroup}'], digest)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        actor.verified_worker_binding(path, 'inv1', 123, 456,
                                      [f'0::{cgroup}'], digest)


def test_terminal_fast_result_requires_bound_workers(tmp_path, monkeypatch):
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
    result = {'experiment_id': 'APV3ONEGEN1470',
              'status': 'one_unforced_generation_diagnostic_complete',
              'unit': monitor.UNIT, 'workers': workers,
              'branch': 'neither_reference_unresolved', 'manifest_sha256': monitor.sha(tmp_path / 'manifest.json'),
              'worker_receipt_sha256': monitor.sha(receipt_path), 'invocation_id': 'inv1',
              'main_pid': 123, 'main_start_ticks': start, 'cgroup': cgroup,
              'request_count': 1, 'generated_token_count_discarded': 1,
              'sampled_token_id_discarded': 17, 'prompt_length': 1449,
              'input_ids_sha256': actor.PROMPT_SHA, 'target_token_id': 3927,
              'target_position': 1449, 'api_selected_raw_generated_logprob': -1.5}
    (tmp_path / 'result.json').write_text(json.dumps(result))
    system.active = False  # Completed between 5-second monitor ticks.
    assert instance.tick() is False
    assert not system.stopped
    result['invocation_id'] = 'foreign'
    (tmp_path / 'result.json').write_text(json.dumps(result))
    with pytest.raises(RuntimeError, match='bound worker'):
        instance.tick()
    (tmp_path / 'monitor_receipts/workers.json').unlink()
    with pytest.raises(RuntimeError, match='bound worker'):
        instance.tick()
