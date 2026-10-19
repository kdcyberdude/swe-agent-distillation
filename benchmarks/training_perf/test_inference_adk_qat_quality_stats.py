import pytest

from benchmarks.training_perf import inference_adk_qat_quality_stats as stats


@pytest.mark.parametrize('cells, bounds', [
    ((36, 12, 2, 0), (.0569, .3404)),
    ((20, 12, 2, 16), (.0562, .3292)),
    ((18, 12, 2, 18), (.0562, .3290)),
    ((35, 14, 0, 1), (.1461, .4175)),
    ((0, 29, 1, 0), (.6666, .9882)),
    ((54, 0, 0, 0), (-.0664, .0664)),
    ((27, 0, 0, 27), (-.0351, .0351)),
])
def test_published_newcombe_method10_tableIII(cells, bounds):
    # Independent published values, rounded to four decimal places.
    assert stats.interval(*cells) == pytest.approx(bounds, abs=.000051)
    reverse = stats.interval(cells[0], cells[2], cells[1], cells[3])
    assert reverse == pytest.approx([-bounds[1], -bounds[0]], abs=.000051)


def rows(kind, cells):
    values = []
    for pair, count in zip(((True, True), (False, True), (True, False), (False, False)), cells):
        start = len(values)
        values.extend(dict(dataset=kind, index=start+i, reference_passed=pair[0], passed=pair[1])
                      for i in range(count))
    return values


def test_exact_mcnemar_known_binomial_tail_is_not_noninferiority():
    result = stats.comparison(rows('x', (10, 0, 5, 10)))
    assert result['mcnemar_exact_two_sided_p'] == 2/32
    result = stats.assess(rows('x', (50, 1, 1, 48)), dict(x=100))
    assert result['verdict'] == 'inconclusive' and not result['paired_quality_passed']


def test_per_benchmark_guard_prevents_pooled_gains_masking_a_decline():
    result = stats.assess(rows('x', (100, 0, 100, 100)) + rows('y', (100, 200, 0, 0)), dict(x=300, y=300))
    assert result['aggregate_observed_mix']['delta_percentage_points'] > 0
    assert result['verdict'] == 'degradation_detected'


def test_lost_cases_can_coexist_with_statistically_supported_improvement():
    result = stats.assess(rows('x', (50, 40, 1, 9)), dict(x=100))
    assert result['benchmarks']['x']['lost'] == 1
    assert result['verdict'] == 'no_degradation_established' and result['paired_quality_passed']


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'ungraded'])
def test_incomplete_or_unpaired_scores_are_invalid(change):
    data = rows('x', (5, 1, 1, 3))
    if change == 'missing':
        data.pop()
    elif change == 'duplicate':
        data[-1] = data[0]
    else:
        data[-1].pop('reference_passed')
    assert stats.assess(data, dict(x=10))['verdict'] == 'invalid'
