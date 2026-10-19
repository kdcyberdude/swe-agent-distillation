"""Boundary regressions for the immutable-ledger wall-window analysis."""
from pathlib import Path
import runpy
import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'inference_records/performance/e2b_qat_20261017/preparation/retain_and_audit_v426.py'
MODULE = runpy.run_path(str(SOURCE))
add, window = MODULE['accumulate'], MODULE['new_window']


def step(left, right, flops=100):
    return dict(start_ns=int(left * 1e9), end_ns=int(right * 1e9), invalid_requests=[],
        useful_matrix_flops=flops, uncached_prefill_tokens=7, sampled_tokens=3)


def test_exact_window_edges_are_fully_contained():
    w = window(1, 2)
    add(w, step(1, 2))
    assert (w['lower'], w['upper'], w['prefill'], w['samples']) == (100, 100, 7, 3)


def test_crossing_step_has_only_upper_credit_in_each_bin():
    bins = [window(0, 1), window(1, 2)]
    for w in bins:
        add(w, step(.8, 1.2))
    assert [(w['lower'], w['upper'], w['samples']) for w in bins] == [(0, 100, 0), (0, 100, 0)]


def test_touching_outside_steps_receive_no_credit():
    w = window(1, 2)
    add(w, step(0, 1))
    add(w, step(2, 3))
    assert (w['lower'], w['upper']) == (0, 0)


def test_invalid_or_reversed_intervals_fail():
    with pytest.raises(ValueError):
        add(window(1, 2), step(2, 1))
    bad = step(1.2, 1.4)
    bad['invalid_requests'] = ['invalid']
    with pytest.raises(AssertionError):
        add(window(1, 2), bad)


def test_rebinning_encloses_the_whole_window_total():
    whole, bins = window(0, 2), [window(0, 1), window(1, 2)]
    for row in [step(-.1, .1, 10), step(.2, .3, 20), step(.8, 1.2, 30), step(1.3, 1.4, 40), step(1.9, 2.1, 50)]:
        add(whole, row)
        for w in bins:
            add(w, row)
    assert (whole['lower'], whole['upper']) == (90, 150)
    assert sum(w['lower'] for w in bins) == 60
    assert sum(w['upper'] for w in bins) == 180
