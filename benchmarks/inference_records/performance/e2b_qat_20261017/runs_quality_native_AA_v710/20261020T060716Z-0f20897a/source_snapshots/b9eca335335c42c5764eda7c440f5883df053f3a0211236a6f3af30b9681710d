"""Prospective frozen-benchmark score gate; retain population uncertainty separately.

The user selected no lower score on each frozen benchmark on 2026-10-20.
This score check does not qualify arithmetic or establish population equality.
Historical paired_accuracy_v1 assessments retain their original meaning.
"""
from inference_adk_qat_quality_stats import assess as population_assess


PROTOCOL = 'frozen_benchmark_nonregression_v2'


def assess(records, counts):
    records = list(records)
    valid = (bool(counts) and all(isinstance(kind, str) and type(count) is int and count > 0
                                for kind, count in counts.items()) and
             all(isinstance(row, dict) and isinstance(row.get('dataset'), str) and
                 type(row.get('index')) is int and type(row.get('passed')) is bool and
                 type(row.get('reference_passed')) is bool for row in records))
    population = population_assess(records, counts) if valid else None
    if population is None or population['verdict'] == 'invalid':
        return dict(protocol=PROTOCOL, verdict='invalid', paired_quality_passed=False,
                    reason='Require every unique frozen item and Boolean paired grades',
                    population_confidence=population)
    benchmarks = {kind: dict(value, score_nonregression_passed=(
        value['candidate_correct'] >= value['reference_correct']))
        for kind, value in population['benchmarks'].items()}
    passed = all(value['score_nonregression_passed'] for value in benchmarks.values())
    return dict(protocol=PROTOCOL,
        verdict='benchmark_scores_passed' if passed else 'benchmark_score_regression',
        paired_quality_passed=passed, benchmarks=benchmarks,
        population_confidence=population, numerical_qualification_required=True,
        limitations='Finite frozen-benchmark scores only. Original numerical/finite/semantic checks '
        'remain mandatory. Report the paired intervals and serving variability separately; this '
        'gate does not establish zero population loss, ADK task quality or sustained performance. '
        'No positive score-loss margin or pooling across benchmarks is allowed.')
