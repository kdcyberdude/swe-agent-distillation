"""CPU-only exact-ID and tiny-head hook checks; no vLLM engine is loaded."""
import json
import os
from pathlib import Path
import sys
import threading

import pytest
import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
sys.path.insert(0, str(LAB / 'orchestration'))
import apv3_server_head1472 as actor
import apv3_server_head1472_instrument as hook
import apv3_server_head1472_monitor as monitor


def arm(tmp_path, monkeypatch):
    monkeypatch.setenv('APV3_HEAD1472_MANIFEST_SHA', 'a' * 64)
    monkeypatch.setenv('APV3_HEAD1472_MAIN_PID', '123')
    monkeypatch.setenv('APV3_HEAD1472_MAIN_START_TICKS', '456')
    monkeypatch.setenv('INVOCATION_ID', 'inv-1')
    row = {'schema_version': 1, 'status': 'armed_after_llm_return',
           'experiment_id': 'APV3SERVERHEAD1472',
           'prompt_ids_sha256': hook.PROMPT_SHA,
           'manifest_sha256': 'a' * 64, 'main_pid': 123,
           'main_start_ticks': 456, 'invocation_id': 'inv-1',
           'request_count_max': 1}
    actor.publish_arming(tmp_path / 'arm.json', row)
    return row


def test_frozen_original_ids_and_source_rejection(tmp_path):
    case = actor.replay.validate_capture()
    ids = actor.frozen_ids(case)
    assert len(ids) == 1450 and ids[1449] == 3927
    assert actor.ids_digest(ids) == actor.PROMPT_SHA
    case['generated'][147] = 17
    with pytest.raises(ValueError, match='frozen'):
        actor.frozen_ids(case)
    source = tmp_path / 'prompt_logprob.py'
    source.write_text('untouched')
    with pytest.raises(RuntimeError, match='source changed'):
        hook.validate_source(source, '0' * 64)


def test_mocked_actual_pre_and_postcap_row(tmp_path, monkeypatch):
    monkeypatch.setattr(hook, 'PROMPT_LENGTH', 3)
    monkeypatch.setattr(hook, 'QUERY_INDEX', 1)
    monkeypatch.setattr(hook, 'TARGET_POSITION', 2)
    monkeypatch.setattr(hook, 'TARGET_ID', 2)
    token_ids = torch.tensor([1, 2, 0])
    states = torch.tensor([[1.0], [2.0], [3.0]])
    class Processor:
        def _get_logits(self, states, head, bias):
            return states @ head
        def forward(self, head, states):
            raw = self._get_logits(states, head, None)
            return torch.tanh(raw / 30.0) * 30.0
    class LoRAProcessor:
        def _get_logits(self, states, head, bias):
            return states @ head
    class Model:
        def __init__(self):
            self.logits_processor = Processor()
            self.lm_head = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        def compute_logits(self, states):
            return self.logits_processor.forward(self.lm_head, states)
    model = Model()
    def original(ids, hidden, logits_fn, top_count, mode):
        chunks = [logits_fn(hidden[:2]), logits_fn(hidden[2:])]
        logits = torch.cat(chunks, dim=0)
        scored_ids = torch.stack((ids, logits.argmax(-1)), dim=1)
        scores = torch.log_softmax(logits.float(), -1).gather(-1, scored_ids)
        return scored_ids, scores, torch.ones(3, dtype=torch.int64)
    class Outer:
        def __init__(self):
            self.language_model = model
            self._suppress_token_ids = [3]
        def compute_logits(self, value):
            logits = self.language_model.compute_logits(value)
            logits[:, 3] = -float('inf')
            return logits
    outer = Outer()
    logits_callable = outer.compute_logits
    assert not hasattr(outer, 'lm_head')
    base_get = Processor._get_logits
    lora_get = LoRAProcessor._get_logits
    traced = hook.wrap_prompt_compute(original, torch, tmp_path / 'head147.json',
                                      tmp_path / 'arm.json')
    warmup = traced(torch.tensor([1]), states[:1], logits_callable, 1,
                    'raw_logprobs')  # Short dummy prompt_logprobs=1 warmup.
    assert warmup[0].shape[0] == 1
    assert not (tmp_path / 'head147.json').exists()
    arm(tmp_path, monkeypatch)
    selected_ids, scores, _ = traced(token_ids, states, logits_callable, 1)
    row = json.loads((tmp_path / 'head147.json').read_text())
    assert selected_ids[1, 0].item() == 2
    assert row['selected_pre_softcap_logit'] == 6.0
    assert abs(row['selected_post_softcap_logit'] -
               (torch.tanh(torch.tensor(6.0 / 30)) * 30).item()) < 1e-6
    final_row = torch.tanh(torch.tensor([2., 4., 6., 8.]) / 30) * 30
    final_row[3] = -float('inf')
    assert abs(row['full_vocab_post_softcap_logsumexp'] -
               torch.logsumexp(final_row, 0).item()) < 1e-6
    assert row['outer_suppression_active'] is True
    assert row['target_suppressed_by_outer'] is False
    assert abs(row['vllm_raw_prompt_logprob'] - scores[1, 0].item()) < 1e-7
    assert abs(row['independent_fp32_log_softmax'] - scores[1, 0].item()) < 1e-6
    assert Processor._get_logits is base_get and LoRAProcessor._get_logits is lora_get
    with pytest.raises(FileExistsError):
        traced(token_ids, states, logits_callable, 1)
    with pytest.raises(RuntimeError, match='layout'):
        traced(torch.tensor([1, 3, 0]), states, logits_callable, 1)


def test_lora_wrapper_head_through_outer_delegation(tmp_path, monkeypatch):
    monkeypatch.setattr(hook, 'PROMPT_LENGTH', 3)
    monkeypatch.setattr(hook, 'QUERY_INDEX', 1)
    monkeypatch.setattr(hook, 'TARGET_ID', 2)
    class BaseProcessor:
        def _get_logits(self, states, head, bias):
            return states @ head
        def forward(self, head, states):
            return torch.tanh(self._get_logits(states, head, None) / 30) * 30
    class LoRAProcessor:
        def __init__(self):
            self.base_layer = BaseProcessor()
        def _get_logits(self, states, head, bias):
            return states @ head + 1
        def forward(self, head, states):
            return type(self.base_layer).forward(self, head, states)
    processor = LoRAProcessor()
    head = torch.tensor([[1., 2., 3., 4.]])
    class Inner:
        def __init__(self):
            self.logits_processor = processor
            self.lm_head = head
        def compute_logits(self, states):
            return self.logits_processor.forward(self.lm_head, states)
    class Outer:
        def __init__(self):
            self.language_model = Inner()
        def compute_logits(self, states):
            return self.language_model.compute_logits(states)
    outer = Outer()
    logits_fn = outer.compute_logits
    assert not hasattr(outer, 'logits_processor')
    def original(ids, states, compute, top_count, mode):
        chunks = [compute(states[:2]), compute(states[2:])]
        logits = torch.cat(chunks)
        selected = torch.stack((ids, logits.argmax(-1)), dim=1)
        scores = torch.log_softmax(logits.float(), -1).gather(-1, selected)
        return selected, scores, torch.ones(3, dtype=torch.int64)
    arm(tmp_path, monkeypatch)
    base_get, lora_get = BaseProcessor._get_logits, LoRAProcessor._get_logits
    traced = hook.wrap_prompt_compute(original, torch, tmp_path / 'head147.json',
                                      tmp_path / 'arm.json')
    traced(torch.tensor([1, 2, 0]), torch.tensor([[1.], [2.], [3.]]),
           logits_fn, 1)
    row = json.loads((tmp_path / 'head147.json').read_text())
    assert row['selected_pre_softcap_logit'] == 7.0  # LoRA wrapper delta included.
    assert row['outer_suppression_active'] is False
    assert abs(row['selected_post_softcap_logit'] -
               (torch.tanh(torch.tensor(7.0 / 30)) * 30).item()) < 1e-6
    assert BaseProcessor._get_logits is base_get
    assert LoRAProcessor._get_logits is lora_get
    assert processor._get_logits.__func__ is lora_get
    with pytest.raises(RuntimeError, match='delegated Gemma4 head unavailable'):
        traced(torch.tensor([1, 2, 0]), torch.tensor([[1.], [2.], [3.]]),
               lambda states: processor.forward(head, states), 1)


@pytest.mark.parametrize('call_count', [0, 2])
def test_missing_or_multiple_head_calls_fail_closed(tmp_path, monkeypatch, call_count):
    monkeypatch.setattr(hook, 'PROMPT_LENGTH', 3)
    monkeypatch.setattr(hook, 'QUERY_INDEX', 1)
    monkeypatch.setattr(hook, 'TARGET_ID', 2)
    class BaseProcessor:
        def _get_logits(self, states):
            return states @ torch.tensor([[1., 2., 3., 4.]])
    class LoRAProcessor:
        def _get_logits(self, states):
            return states
    processor = BaseProcessor()
    class Inner:
        def __init__(self):
            self.logits_processor = processor
            self.lm_head = torch.tensor([[1., 2., 3., 4.]])
        def compute_logits(self, states):
            for _ in range(call_count):
                value = self.logits_processor._get_logits(states)
            if call_count == 0:
                value = states @ self.lm_head
            return value
    class Outer:
        def __init__(self):
            self.language_model = Inner()
        def compute_logits(self, states):
            return self.language_model.compute_logits(states)
    logits_fn = Outer().compute_logits
    def original(ids, states, compute, top_count, mode):
        logits = compute(states)
        selected = torch.stack((ids, logits.argmax(-1)), dim=1)
        scores = torch.log_softmax(logits.float(), -1).gather(-1, selected)
        return selected, scores, torch.ones(3, dtype=torch.int64)
    arm(tmp_path, monkeypatch)
    before = BaseProcessor._get_logits
    traced = hook.wrap_prompt_compute(original, torch, tmp_path / 'head147.json',
                                      tmp_path / 'arm.json')
    with pytest.raises(RuntimeError, match='hook unavailable'):
        traced(torch.tensor([1, 2, 0]), torch.tensor([[1.], [2.], [3.]]),
               logits_fn, 1)
    assert BaseProcessor._get_logits is before
    assert not (tmp_path / 'head147.json').exists()


def test_duplicate_and_foreign_arming_rejected(tmp_path, monkeypatch):
    row = arm(tmp_path, monkeypatch)
    assert hook.arming_is_valid(tmp_path / 'arm.json') is True
    with pytest.raises(FileExistsError):
        actor.publish_arming(tmp_path / 'arm.json', row)
    assert not list(tmp_path.glob('.arm.json.*.tmp'))
    (tmp_path / 'arm.json').write_text(json.dumps({**row, 'main_pid': 999}))
    with pytest.raises(RuntimeError, match='foreign'):
        hook.arming_is_valid(tmp_path / 'arm.json')


def test_arming_publication_is_absent_then_complete(tmp_path, monkeypatch):
    monkeypatch.setenv('APV3_HEAD1472_MANIFEST_SHA', 'a' * 64)
    monkeypatch.setenv('APV3_HEAD1472_MAIN_PID', '123')
    monkeypatch.setenv('APV3_HEAD1472_MAIN_START_TICKS', '456')
    monkeypatch.setenv('INVOCATION_ID', 'inv-1')
    row = {'schema_version': 1, 'status': 'armed_after_llm_return',
           'experiment_id': 'APV3SERVERHEAD1472',
           'prompt_ids_sha256': hook.PROMPT_SHA,
           'manifest_sha256': 'a' * 64, 'main_pid': 123,
           'main_start_ticks': 456, 'invocation_id': 'inv-1',
           'request_count_max': 1}
    entered = threading.Event()
    release = threading.Event()
    real_link = os.link
    failures = []
    def paused_link(source, target):
        entered.set()
        if not release.wait(2):
            raise TimeoutError('test publication gate timed out')
        return real_link(source, target)
    monkeypatch.setattr(actor.os, 'link', paused_link)
    def publish():
        try:
            actor.publish_arming(tmp_path / 'arm.json', row)
        except BaseException as error:
            failures.append(error)
    worker = threading.Thread(target=publish)
    worker.start()
    try:
        assert entered.wait(2)
        assert hook.arming_is_valid(tmp_path / 'arm.json') is False
        assert not (tmp_path / 'arm.json').exists()
    finally:
        release.set()
        worker.join(2)
    assert not worker.is_alive() and not failures
    assert hook.arming_is_valid(tmp_path / 'arm.json') is True
    assert json.loads((tmp_path / 'arm.json').read_text()) == row
    assert not list(tmp_path.glob('.arm.json.*.tmp'))


def test_reader_during_partial_temp_write_sees_unarmed(tmp_path, monkeypatch):
    monkeypatch.setenv('APV3_HEAD1472_MANIFEST_SHA', 'a' * 64)
    monkeypatch.setenv('APV3_HEAD1472_MAIN_PID', '123')
    monkeypatch.setenv('APV3_HEAD1472_MAIN_START_TICKS', '456')
    monkeypatch.setenv('INVOCATION_ID', 'inv-1')
    row = {'schema_version': 1, 'status': 'armed_after_llm_return',
           'experiment_id': 'APV3SERVERHEAD1472',
           'prompt_ids_sha256': hook.PROMPT_SHA,
           'manifest_sha256': 'a' * 64, 'main_pid': 123,
           'main_start_ticks': 456, 'invocation_id': 'inv-1',
           'request_count_max': 1}
    entered = threading.Event()
    release = threading.Event()
    real_dump = json.dump
    failures = []
    def paused_dump(value, stream, **kwargs):
        stream.write('{')
        stream.flush()
        entered.set()
        if not release.wait(2):
            raise TimeoutError('test partial-write gate timed out')
        stream.seek(0)
        stream.truncate()
        real_dump(value, stream, **kwargs)
    monkeypatch.setattr(actor.json, 'dump', paused_dump)
    def publish():
        try:
            actor.publish_arming(tmp_path / 'arm.json', row)
        except BaseException as error:
            failures.append(error)
    worker = threading.Thread(target=publish)
    worker.start()
    try:
        assert entered.wait(2)
        assert list(tmp_path.glob('.arm.json.*.tmp'))
        assert hook.arming_is_valid(tmp_path / 'arm.json') is False
    finally:
        release.set()
        worker.join(2)
    assert not worker.is_alive() and not failures
    assert hook.arming_is_valid(tmp_path / 'arm.json') is True


def test_frozen_controls_and_seven_gpu_parser():
    manifest = actor.validate_manifest()
    plan = json.loads((actor.OUT / 'external_controls_plan.json').read_text())
    assert manifest['id'] == 'APV3SERVERHEAD1472'
    assert plan['gpu_systemd_command'] == monitor.gpu_systemd_command(manifest)
    assert plan['monitor_command'] == monitor.MONITOR_COMMAND
    assert plan['telemetry_command'] == monitor.TELEMETRY_COMMAND
    assert monitor.parse_free('\n'.join(f'{i}, 4096' for i in range(7))) == {0: 4096, 1: 4096, 5: 4096}
    with pytest.raises(RuntimeError):
        monitor.parse_free('\n'.join(f'{i}, 4096' for i in range(6) if i != 5))


def test_fast_result_still_writes_worker_binding(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, 'OUT', tmp_path)
    monkeypatch.setattr(monitor, 'verify_launch', lambda: ('command-digest', 123))
    (tmp_path / 'result.json').write_text('{}')
    cgroup = (f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/'
              f'app.slice/{monitor.UNIT}')
    start = 100 * os.sysconf('SC_CLK_TCK')
    workers = {uuid: [{'pid': 200 + index, 'start_ticks': start + index}]
               for index, uuid in enumerate(monitor.GPU_UUIDS)}
    class FakeSystem:
        def properties(self):
            return {'ActiveState': 'active', 'InvocationID': 'inv-1',
                    'ControlGroup': cgroup, 'MainPID': '123'}
        def main_identity(self, pid, group):
            assert (pid, group) == (123, cgroup)
            return pid, start
        def health(self, group):
            return None
        def free_mib(self):
            return {0: 4096, 1: 4096, 5: 4096}
        def selected_workers(self, group):
            assert group == cgroup
            return workers
        def stop_exact(self, *args):
            pytest.fail('valid fast result must not stop unit')
    instance = monitor.Monitor(FakeSystem(), now_ns=lambda: 101_000_000_000)
    assert instance.tick() is False
    receipt = json.loads((tmp_path / 'monitor_receipts/workers.json').read_text())
    assert receipt['workers'] == workers
    assert receipt['cgroup'] == cgroup
    assert receipt['command_sha256'] == 'command-digest'
    assert receipt['main_pid'] == 123
    assert receipt['main_start_ticks'] == start
    assert instance.tick() is False  # Durable receipt is accepted after a quick exit.


def test_load_binding_survives_request_between_ticks(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, 'OUT', tmp_path)
    monkeypatch.setattr(monitor, 'verify_launch', lambda: ('command-digest', 123))
    cgroup = (f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/'
              f'app.slice/{monitor.UNIT}')
    start = 100 * os.sysconf('SC_CLK_TCK')
    workers = {uuid: [{'pid': 200 + index, 'start_ticks': start + index}]
               for index, uuid in enumerate(monitor.GPU_UUIDS)}
    class FakeSystem:
        def properties(self):
            return {'ActiveState': 'active', 'InvocationID': 'inv-1',
                    'ControlGroup': cgroup, 'MainPID': '123'}
        def main_identity(self, pid, group):
            return pid, start
        def health(self, group):
            return None
        def free_mib(self):
            return {0: 4096, 1: 4096, 5: 4096}
        def selected_workers(self, group):
            return workers
        def stop_exact(self, *args):
            pytest.fail('bound result must not stop unit')
    instance = monitor.Monitor(FakeSystem(), now_ns=lambda: 101_000_000_000)
    assert instance.tick() is True  # Model load: all three workers now present.
    workers.clear()  # GPU processes can exit after fast request, before next tick.
    workers.update({uuid: [] for uuid in monitor.GPU_UUIDS})
    (tmp_path / 'result.json').write_text('{}')
    assert instance.tick() is False
    receipt = json.loads((tmp_path / 'monitor_receipts/workers.json').read_text())
    assert all(receipt['workers'][uuid] for uuid in monitor.GPU_UUIDS)


def test_result_without_complete_workers_stops_exact_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, 'OUT', tmp_path)
    monkeypatch.setattr(monitor, 'verify_launch', lambda: ('command-digest', 123))
    (tmp_path / 'result.json').write_text('{}')
    cgroup = (f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/'
              f'app.slice/{monitor.UNIT}')
    start = 100 * os.sysconf('SC_CLK_TCK')
    stopped = []
    class FakeSystem:
        def properties(self):
            return {'ActiveState': 'active', 'InvocationID': 'inv-1',
                    'ControlGroup': cgroup, 'MainPID': '123'}
        def main_identity(self, pid, group):
            return pid, start
        def health(self, group):
            return None
        def free_mib(self):
            return {0: 4096, 1: 4096, 5: 4096}
        def selected_workers(self, group):
            return {uuid: [] for uuid in monitor.GPU_UUIDS}
        def stop_exact(self, *args):
            stopped.append(args)
    assert monitor.Monitor(FakeSystem(), now_ns=lambda: 101_000_000_000).tick() is False
    assert stopped == [('inv-1', cgroup, (123, start))]
    assert not (tmp_path / 'monitor_receipts/workers.json').exists()
    assert json.loads((tmp_path / 'monitor_receipts/stop.json').read_text())['reason'] == 'result_missing_worker_binding'


def test_selected_worker_foreign_process_rejected(monkeypatch):
    owned, foreign = monitor.GPU_UUIDS[:2]
    raw = f'{owned}, 200\n{foreign}, 201\n'
    monkeypatch.setattr(monitor.subprocess, 'check_output', lambda *args, **kwargs: raw)
    system = monitor.System()
    monkeypatch.setattr(system, 'identity', lambda pid, group: 100 if pid == 200 else None)
    with pytest.raises(RuntimeError, match='Unowned process'):
        system.selected_workers('/owned/cgroup')


def test_foreign_worker_stops_owned_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, 'OUT', tmp_path)
    monkeypatch.setattr(monitor, 'verify_launch', lambda: ('command-digest', 123))
    cgroup = (f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/'
              f'app.slice/{monitor.UNIT}')
    start = 100 * os.sysconf('SC_CLK_TCK')
    stopped = []
    class FakeSystem:
        def properties(self):
            return {'ActiveState': 'active', 'InvocationID': 'inv-1',
                    'ControlGroup': cgroup, 'MainPID': '123'}
        def main_identity(self, pid, group):
            return pid, start
        def health(self, group):
            return None
        def free_mib(self):
            return {0: 4096, 1: 4096, 5: 4096}
        def selected_workers(self, group):
            raise RuntimeError('Unowned process on selected GPU')
        def stop_exact(self, *args):
            stopped.append(args)
    assert monitor.Monitor(FakeSystem(), now_ns=lambda: 101_000_000_000).tick() is False
    assert stopped == [('inv-1', cgroup, (123, start))]
    assert json.loads((tmp_path / 'monitor_receipts/stop.json').read_text())['reason'] == 'selected_gpu_worker_provenance_failed'


def test_inactive_fast_result_without_worker_receipt_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, 'OUT', tmp_path)
    monkeypatch.setattr(monitor, 'verify_launch', lambda: ('command-digest', 123))
    (tmp_path / 'result.json').write_text('{}')
    class FakeSystem:
        def properties(self):
            return {'ActiveState': 'inactive'}
    with pytest.raises(RuntimeError, match='lacks bound worker receipt'):
        monitor.Monitor(FakeSystem()).tick()
