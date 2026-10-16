"""A shared stop cannot let a slightly later local timer fail its strict600s guard."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

p=Path(__file__).with_name('research')/'small_sft50_sustained_controller_v6.py'
spec=importlib.util.spec_from_file_location('sft50_stop',p);candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)


def bridge(elapsed):
    return SimpleNamespace(ingress_record=dict(start_ns=10_000_000_000),
                           inner=SimpleNamespace(observed_end_ns=10_000_000_000+int(elapsed*1e9)))


def test_rank0_ready_does_not_stop_before_slowest_private_timer():
    elapsed=[600.002575,600.002725,600.002846,600.000803,599.998822,600.002575]
    flags=[candidate.ready600(t,0,600,bridge(600.001)) for t in elapsed]
    assert flags[0] and not flags[4] and min(flags)==False
    assert min(candidate.ready600(t+4.5,0,600,bridge(604.501)) for t in elapsed)


@pytest.mark.parametrize('local,common,expected',[(600,600,True),(600.1,599.999,False),(599.999,600.1,False)])
def test_both_unrelaxed600_intervals_required(local,common,expected):
    assert candidate.ready600(local,0,600,bridge(common))==expected
