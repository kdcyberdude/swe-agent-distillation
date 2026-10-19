"""Exact primal dispatch with unchanged backward code and head/query schedule."""
from types import SimpleNamespace
import sys

import pytest
import torch

from benchmarks.training_perf import small_sft_forward_candidate as candidate
from benchmarks.training_perf import small_sft_forward_qualify_probe as probe
from benchmarks.training_perf.test_small_sft_schedule_binding import FakeTorch, semantics


@pytest.mark.parametrize('cap', [(8, 9), (12, 0)])
@pytest.mark.parametrize('case', candidate.CASES)
def test_only_primal_changes_and_full_backward_schedule_survives(monkeypatch, cap, case):
    control, actual = FakeTorch(cap), FakeTorch(cap)
    candidate.schedule.create(control, enabled=True, tile=0)
    candidate.create(actual, enabled=True, case=case)
    old = control.ops_registered['small_sft::global_bmm_backward'].__globals__['_vjp']
    new = actual.ops_registered['small_sft::global_bmm_backward'].__globals__['_vjp']
    assert semantics(new.__code__) == semantics(old.__code__)
    cells = lambda fn: dict(zip(fn.__code__.co_freevars, [c.cell_contents for c in fn.__closure__]))
    assert cells(new)['group_heads'] == cells(old)['group_heads'] == (4 if cap[0] == 8 else 1)
    calls = []

    def native(torch, q, k, v, **kwargs):
        calls.append((q, k, v, kwargs))
        return 'Y', 'LSE'

    def split(torch, q, k, v, **kwargs):
        calls.append((q, k, v, kwargs))
        return 'Y', 'LSE', 'resources'

    monkeypatch.setattr(candidate.resources, 'native', lambda: SimpleNamespace(forward=native))
    monkeypatch.setattr(candidate.resources, 'forward', split)
    assert actual.ops_registered['small_sft::global_stream_forward']('q', 'k', 'v') == ('Y', 'LSE')
    expected = dict(zip(('tile', 'columns', 'warps'),
                        (candidate.NATIVE[case][0], 64, candidate.NATIVE[case][1]))) if case in candidate.NATIVE else dict(case=case)
    assert calls == [('q', 'k', 'v', expected)]


def test_admission_and_CPU_qualification_help(monkeypatch):
    with pytest.raises(ValueError, match='Explicit'):
        candidate.create(None, case='control')
    with pytest.raises(ValueError, match='Explicit'):
        candidate.create(None, enabled=True, case='unmeasured')
    monkeypatch.setattr(sys, 'argv', ['forward-qualify', '--help'])
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 0


def test_capture_values_and_actual_query_KV_storage_layout():
    q = torch.randn(1, 8, 17, 512, dtype=torch.bfloat16)
    k, v = [torch.randn(1, 1, 17, 512, dtype=torch.bfloat16) for _ in range(2)]
    incoming = torch.randn(1, 17, 8, 512, dtype=torch.bfloat16)
    actual = probe.restore_layout(q, k, v, incoming)
    assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(actual, (q, k, v, incoming)))
    assert actual[0].transpose(1, 2).stride()[1:3] == (4096, 512)
    assert all(t.transpose(1, 2).expand(-1, -1, 8, -1).stride()[1:3] == (512, 0) for t in actual[1:3])
    assert actual[3] is incoming
