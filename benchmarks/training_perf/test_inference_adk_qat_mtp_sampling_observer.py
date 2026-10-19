from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from inference_adk_qat_mtp_phase_observer import PhaseObserver
from inference_adk_qat_mtp_sampling_observer import SamplingObserver, MAX_FRAMES


class Array(list):
    def tolist(self): return list(self)


class Tensor:
    def __init__(self, values): self.values = list(values)


class Model:
    def compute_logits(self, hidden, *, flag=None):
        assert flag is hidden
        return self.logits


class Runner:
    def sample(self, hidden, inputs, grammar, *, flag):
        assert grammar is hidden and flag is hidden
        self.calls += 1
        self.model.compute_logits(hidden, flag=hidden)
        # Native sampling may modify logits after the observer copies them.
        self.model.logits.values[0] = 99
        if self.fail:
            raise ValueError('native sampling error')
        return self.result


def fixture():
    runner = Runner()
    runner.calls, runner.fail = 0, False
    runner.model = Model()
    runner.model.logits = Tensor([1, 2, 3])
    runner.sampler = NS(sampling_states=NS(**{name:NS(np=Array([42, 42]), gpu=Tensor([42, 42]))
        for name in ('seeds', 'temperature', 'top_p', 'top_k', 'min_p')}))
    runner.req_states = NS(num_computed_tokens=NS(gpu=Tensor([31485, 31485])))
    runner.speculator = NS(draft_logits=Tensor([5, 6]))
    runner.result = (NS(sampled_token_ids=Tensor([7, 8])), Tensor([1, 1]), Tensor([0, 0]))
    data = NS(req_ids=['72-abcd1234'], num_reqs=1, has_prefill=True, num_draft_tokens=0,
        num_computed_tokens_np=Array([31424]), num_scheduled_tokens=Array([61]),
        idx_mapping_np=Array([1]), cu_num_logits_np=Array([0, 1]))
    for name in ('idx_mapping', 'expanded_idx_mapping', 'expanded_local_pos', 'positions',
                 'input_ids', 'logits_indices', 'cu_num_logits', 'query_start_loc'):
        setattr(data, name, Tensor([1]))
    phase = PhaseObserver(runner, lambda: None)
    phase.active = dict(index=0)
    observer = SamplingObserver(runner, phase, deepcopy).install()
    return runner, data, phase, observer


def test_partial_admission_is_captured_and_native_objects_and_arguments_are_preserved():
    runner, data, phase, observer = fixture()
    sentinel = object()
    assert runner.sample(sentinel, data, sentinel, flag=sentinel) is runner.result
    row = observer.records[0]
    assert row['num_reqs'] == 1 and row['has_prefill'] and row['complete']
    assert row['idx_mapping_cpu'] == [1] and row['sampling_CPU']['seeds'] == [42, 42]
    assert row['tensors']['target_logits'].values == [1, 2, 3]
    assert 'draft_logits' not in row['tensors']
    assert phase.active['sampling_probe_excluded']
    assert observer.current is None
    phase.restore()
    assert 'sample' not in runner.__dict__ and 'compute_logits' not in runner.model.__dict__


def test_verifier_input_and_returned_sample_buffers_are_copied_before_reuse():
    runner, data, phase, observer = fixture()
    data.num_draft_tokens = 4
    data.has_prefill = False
    sentinel = object()
    result = runner.sample(sentinel, data, sentinel, flag=sentinel)
    runner.speculator.draft_logits.values[0] = 100
    result[0].sampled_token_ids.values[0] = 200
    row = observer.records[0]
    assert row['tensors']['draft_logits'].values == [5, 6]
    assert row['tensors']['sampled_token_ids'].values == [7, 8]
    assert result is runner.result and runner.calls == 1
    phase.restore()


def test_capture_bound_does_not_skip_native_calls_or_extend_to_unobserved_phases():
    runner, data, phase, observer = fixture()
    sentinel = object()
    for index in range(MAX_FRAMES + 2):
        phase.active = dict(index=index)
        runner.sample(sentinel, data, sentinel, flag=sentinel)
    assert len(observer.records) == MAX_FRAMES and runner.calls == MAX_FRAMES + 2
    phase.active = None
    runner.sample(sentinel, data, sentinel, flag=sentinel)
    assert len(observer.records) == MAX_FRAMES and runner.calls == MAX_FRAMES + 3
    phase.restore()


def test_native_exception_is_preserved_and_partial_snapshot_does_not_leak_into_next_call():
    runner, data, phase, observer = fixture()
    runner.fail = True
    sentinel = object()
    with pytest.raises(ValueError, match='native sampling error'):
        runner.sample(sentinel, data, sentinel, flag=sentinel)
    assert not observer.records[0]['complete'] and observer.current is None
    phase.restore()
    assert 'sample' not in runner.__dict__ and 'compute_logits' not in runner.model.__dict__
