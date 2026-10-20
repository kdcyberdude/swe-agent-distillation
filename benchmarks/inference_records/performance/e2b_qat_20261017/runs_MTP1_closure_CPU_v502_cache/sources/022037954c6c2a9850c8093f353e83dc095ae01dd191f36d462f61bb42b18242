from copy import deepcopy
import json
import pytest

from benchmarks.training_perf.inference_adk_qat_readout import sustained_above, sustained_above_10, step_work


def test_milestone_requires_the_complete_clean_interval_and_every_minute_above_target():
    measurement = dict(valid_600second_window=True, seconds=600,
        useful_BF16_reference_MFU_pct_lower=11,
        observed_completed_summaries=5, observed_context_failures=0,
        one_minute_MFU_bounds=[dict(start_seconds=i * 60, seconds=60, lower_pct=10.01) for i in range(10)])
    assert sustained_above_10(measurement)
    assert not sustained_above(measurement, 50)
    higher = deepcopy(measurement)
    higher['useful_BF16_reference_MFU_pct_lower'] = 51
    for row in higher['one_minute_MFU_bounds']:
        row['lower_pct'] = 50.01
    assert sustained_above(higher, 50)
    higher['one_minute_MFU_bounds'][0]['lower_pct'] = 50
    assert not sustained_above(higher, 50)
    for field, value in [('seconds', 120), ('valid_600second_window', False),
                         ('observed_context_failures', 1), ('observed_completed_summaries', 0),
                         ('useful_BF16_reference_MFU_pct_lower', 10)]:
        assert not sustained_above_10(measurement | {field: value})
    lower = deepcopy(measurement)
    lower['one_minute_MFU_bounds'][7]['lower_pct'] = 10
    assert not sustained_above_10(lower)
    lower['one_minute_MFU_bounds'][7]['lower_pct'] = 11
    lower['one_minute_MFU_bounds'][7]['start_seconds'] += 1
    assert not sustained_above_10(lower)
    assert not sustained_above_10(measurement | {'one_minute_MFU_bounds': measurement['one_minute_MFU_bounds'][:9]})


def test_step_intervals_bound_crossing_work_instead_of_assigning_it_to_completion(tmp_path):
    directory = tmp_path / 'step_work'
    directory.mkdir()
    for rank in range(6):
        rows = [dict(type='metadata', rank=rank, ledger={}, source_sha256='fixture')]
        for begin, end, work in ((102, 103, 100), (159, 161, 200), (200, 201, 300)):
            rows.append(dict(type='step', start_ns=begin * 10**9, end_ns=end * 10**9,
                             useful_matrix_flops=work, invalid_requests=[],
                             uncached_prefill_tokens=1, sampled_tokens=1))
        (directory / f'{rank}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    result = step_work(tmp_path, 100, 220)
    peak = 1124.1e12
    assert result['valid'] and result['lower_pct'] == result['upper_pct'] == 100 * 3600 / (120 * peak)
    first, second = result['one_minute_MFU_bounds']
    assert first['lower_pct'] == pytest.approx(100 * 600 / (60 * peak))
    assert first['upper_pct'] == second['lower_pct'] == pytest.approx(100 * 1800 / (60 * peak))
    assert second['upper_pct'] == pytest.approx(100 * 3000 / (60 * peak))
