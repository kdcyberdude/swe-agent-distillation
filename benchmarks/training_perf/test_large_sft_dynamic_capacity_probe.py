import inspect

import pytest

from benchmarks.training_perf import large_sft_dynamic_capacity_probe as m


def test_source_inverse_retains_all_full_bit_overflow_canary_resource_and_timing_gates():
    source=m.source()
    for before,after in reversed(m.SEAMS):source=source.replace(after,before,1)
    assert source==inspect.getsource(m.parent.run)
    assert m.run.__globals__['candidate'] is m.candidate and m.run.__globals__['native'] is m.candidate.native
    assert m.run.__globals__['validate_plan'] is m.validate_plan


def test_extra_guard_requires_runtime_capacity_and_compile_warmup(monkeypatch):
    pairs=object();monkeypatch.setattr(m.parent,'validate_plan',lambda p:pairs)
    assert m.validate_plan(dict(runtime_capacity=True,warm_compile_before_measured=True)) is pairs
    for plan in (dict(runtime_capacity=False,warm_compile_before_measured=True),dict(runtime_capacity=True,warm_compile_before_measured=False)):
        with pytest.raises(AssertionError):m.validate_plan(plan)
