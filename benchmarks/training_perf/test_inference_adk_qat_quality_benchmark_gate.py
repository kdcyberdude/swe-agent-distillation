from copy import deepcopy
import unittest

from inference_adk_qat_quality_benchmark_gate import assess
from inference_adk_qat_quality_stats import assess as population_assess


def rows(kind, outcomes):
    return [dict(dataset=kind, index=i, reference_passed=old, passed=new)
            for i, (old, new) in enumerate(outcomes)]


class BenchmarkGateTests(unittest.TestCase):
    def test_perfect_retrieval_tie_passes_scores_and_preserves_uncertainty(self):
        data = rows('retrieval', [(True, True)] * 18)
        original = deepcopy(data)
        result = assess(data, dict(retrieval=18))
        self.assertTrue(result['paired_quality_passed'])
        self.assertTrue(result['numerical_qualification_required'])
        self.assertEqual(result['population_confidence'], population_assess(data, dict(retrieval=18)))
        self.assertEqual(result['population_confidence']['verdict'], 'inconclusive')
        self.assertFalse(result['population_confidence']['paired_quality_passed'])
        low, high = result['benchmarks']['retrieval']['interval_percentage_points']
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        self.assertEqual(data, original)

    def test_gains_on_another_benchmark_cannot_hide_a_lower_score(self):
        data = rows('math', [(True, True), (True, False)])
        data += rows('code', [(False, True)] * 3)
        result = assess(data, dict(math=2, code=3))
        self.assertGreater(result['population_confidence']['aggregate_observed_mix']['delta_percentage_points'], 0)
        self.assertEqual(result['verdict'], 'benchmark_score_regression')
        self.assertFalse(result['paired_quality_passed'])
        self.assertFalse(result['benchmarks']['math']['score_nonregression_passed'])
        self.assertTrue(result['benchmarks']['code']['score_nonregression_passed'])

    def test_equal_score_answer_swaps_remain_diagnostics(self):
        result = assess(rows('code', [(True, False), (False, True)]), dict(code=2))
        self.assertTrue(result['paired_quality_passed'])
        self.assertEqual(result['benchmarks']['code']['gained'], 1)
        self.assertEqual(result['benchmarks']['code']['lost'], 1)

    def test_missing_duplicate_unpaired_and_malformed_grades_fail(self):
        base = rows('x', [(True, True), (True, True)])
        cases = [base[:-1], [base[0], base[0]], base + rows('y', [(True, True)])]
        for field, value in [('passed', 1), ('reference_passed', None), ('index', True), ('dataset', 1)]:
            changed = deepcopy(base)
            changed[0][field] = value
            cases.append(changed)
        missing = deepcopy(base)
        del missing[0]['reference_passed']
        cases.extend([missing, [None]])
        for data in cases:
            with self.subTest(data=data):
                result = assess(data, dict(x=2))
                self.assertEqual(result['verdict'], 'invalid')
                self.assertFalse(result['paired_quality_passed'])

    def test_empty_or_invalid_corpus_cannot_pass(self):
        for counts in ({}, {'x': 0}, {'x': True}, {'x': -1}):
            with self.subTest(counts=counts):
                self.assertFalse(assess([], counts)['paired_quality_passed'])


if __name__ == '__main__':
    unittest.main()
