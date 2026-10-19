from types import SimpleNamespace

import pytest

from inference_adk_qat_mtp_phase_observer import PhaseObserver


class Event:
    tick = 0

    def record(self):
        self.time = Event.tick
        Event.tick += 1

    def elapsed_time(self, other):
        return other.time - self.time


class Values(list):
    def tolist(self):
        return list(self)


class Timing:
    def record_batch(self, inputs, full_graph):
        return None

    def forward_start(self):
        return None


class Proposer:
    fail = False

    def _fused_multi_step_decode(self, count, skip, descriptor):
        if self.fail:
            raise RuntimeError('native proposer failure')
        return self.token

    def _multi_step_decode(self, count, skip, descriptor):
        return self.token

    def propose(self):
        return self._fused_multi_step_decode(64, False,
            SimpleNamespace(cg_mode='FULL', num_tokens=64))


class Runner:
    def __init__(self):
        self.step_timing, self.speculator, self.token = Timing(), Proposer(), object()
        self.speculator.token = self.token

    def execute_model(self, scheduled):
        if scheduled.total_num_scheduled_tokens:
            inputs = SimpleNamespace(num_reqs=64, num_tokens=320, has_prefill=False,
                num_draft_tokens=256, num_scheduled_tokens=Values([5] * 64),
                num_computed_tokens_np=Values([31485] * 64))
            self.step_timing.record_batch(inputs, True)
            self.step_timing.forward_start()
        return self.token

    def sample(self):
        return self.token

    def sample_tokens(self):
        self.sample()
        return self.speculator.propose()


def test_native_returns_events_and_graph_metadata_survive_then_exact_methods_restore():
    runner = Runner()
    execute, sample = runner.execute_model, runner.sample_tokens
    observer = PhaseObserver(runner, Event).install()
    assert runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=320)) is runner.token
    assert runner.sample_tokens() is runner.token
    observer.restore()
    assert runner.execute_model == execute and runner.sample_tokens == sample
    assert 'execute_model' not in runner.__dict__ and 'propose' not in runner.speculator.__dict__
    row, = observer.resolve()
    assert row['num_reqs'] == 64 and not row['has_prefill'] and row['target_full_graph']
    assert row['draft_path'] == 'fused' and row['draft_graph_mode'] == 'FULL'
    events = row['event_ms']
    assert events['execute_begin'] <= events['target_begin'] <= events['execute_end']
    assert events['sample_begin'] <= events['head_begin'] <= events['head_end']
    assert events['head_end'] <= events['propose_begin'] <= events['propose_end'] <= events['sample_end']


def test_native_exception_propagates_and_records_partial_failure_with_restoration():
    runner = Runner()
    runner.speculator.fail = True
    original = runner.speculator.propose
    observer = PhaseObserver(runner, Event).install()
    try:
        runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=320))
        with pytest.raises(RuntimeError, match='native proposer failure'):
            runner.sample_tokens()
    finally:
        observer.restore()
    row, = observer.resolve()
    assert row['failed'] and 'propose_end' in row['event_ms'] and 'sample_end' in row['event_ms']
    assert runner.speculator.propose == original


def test_empty_step_gets_no_false_phase_credit_and_probe_frame_is_marked():
    runner = Runner()
    def probe(inputs, frame):
        frame['physical_page_probe_excluded'] = True
    observer = PhaseObserver(runner, Event, probe).install()
    try:
        assert runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=0)) is runner.token
        assert not observer.frames
        runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=320))
        runner.sample_tokens()
    finally:
        observer.restore()
    assert observer.resolve()[0]['physical_page_probe_excluded']


def test_preexisting_instance_override_is_restored_without_deleting_it():
    runner = Runner()
    original = lambda: runner.token
    runner.sample = original
    observer = PhaseObserver(runner, Event).install()
    observer.restore()
    assert runner.sample is original
