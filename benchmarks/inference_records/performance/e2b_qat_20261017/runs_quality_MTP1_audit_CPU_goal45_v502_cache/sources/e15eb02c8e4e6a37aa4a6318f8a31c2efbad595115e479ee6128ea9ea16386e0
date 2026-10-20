"""Paired accuracy uncertainty; answer swaps are diagnostics, not a failure rule.

Newcombe (1998), method10, https://doi.org/10.1002/(SICI)1097-0258(19981130)17:22<2635::AID-SIM954>3.0.CO;2-C
provides a paired score interval that also handles zero discordant observations.
Intervals concern a population of independent benchmark items, conditional on
these two serving runs. They do not estimate serving run-to-run variability.
"""
from collections import Counter
from math import comb, sqrt
from statistics import NormalDist


def interval(both_correct, gained, lost, both_incorrect, confidence=.95):
    cells = (both_correct, gained, lost, both_incorrect)
    if any(type(n) is not int or n < 0 for n in cells) or not sum(cells):
        raise ValueError('Require nonnegative integer paired counts and at least one item')
    if not 0 < confidence < 1:
        raise ValueError('Confidence must be between zero and one')
    n = sum(cells)
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    def wilson(correct):
        p = correct / n
        center = (p + z*z / (2*n)) / (1 + z*z/n)
        radius = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
        return max(0., center-radius), min(1., center+radius)
    candidate, reference = (both_correct+gained)/n, (both_correct+lost)/n
    cl, cu = wilson(both_correct+gained)
    rl, ru = wilson(both_correct+lost)
    product = (both_correct+gained)*(lost+both_incorrect)*(both_correct+lost)*(gained+both_incorrect)
    numerator = both_correct*both_incorrect - gained*lost
    if numerator > 0:
        numerator = max(numerator - n/2, 0.)
    rho = numerator/sqrt(product) if product else 0.
    def radius(a, b):
        return sqrt(max(0., a*a - 2*rho*a*b + b*b))
    delta = candidate-reference
    return [max(-1., delta-radius(candidate-cl, ru-reference)),
            min(1., delta+radius(cu-candidate, reference-rl))]


def comparison(records, confidence=.95):
    cells = Counter((r['reference_passed'], r['passed']) for r in records)
    both, gain, loss, neither = (cells[key] for key in ((True, True), (False, True), (True, False), (False, False)))
    n = both+gain+loss+neither
    discordant = gain+loss
    # Exact two-sided McNemar: under equal marginal accuracy, discordant signs
    # have Binomial(discordant, .5). This p value is not an equivalence test.
    p = min(1., 2*sum(comb(discordant, i) for i in range(min(gain, loss)+1))/2**discordant)
    return dict(total=n, reference_correct=both+loss, candidate_correct=both+gain,
        gained=gain, lost=loss, both_correct=both, both_incorrect=neither,
        delta_percentage_points=100*(gain-loss)/n,
        confidence=confidence, interval_percentage_points=[100*x for x in interval(both, gain, loss, neither, confidence)],
        mcnemar_exact_two_sided_p=p)


def assess(records, counts):
    expected = {(kind, index) for kind, count in counts.items() for index in range(count)}
    keys = [(r['dataset'], r['index']) for r in records]
    if (len(keys) != len(expected) or set(keys) != expected or
            any(type(r.get('passed')) is not bool or type(r.get('reference_passed')) is not bool for r in records)):
        return dict(protocol='paired_accuracy_v1', verdict='invalid', paired_quality_passed=False,
                    reason='Require all unique paired items with Boolean grading outcomes')
    # Bonferroni simultaneous intervals prevent a gain on one benchmark from
    # concealing a supported decline on another. Zero is the current loss margin;
    # a practical nonzero margin must be justified before evaluating candidates.
    by_kind = {}
    for kind in counts:
        rows = [r for r in records if r['dataset'] == kind]
        value = comparison(rows)
        value['simultaneous_95_interval_percentage_points'] = comparison(rows, 1-.05/len(counts))['interval_percentage_points']
        by_kind[kind] = value
    bounds = [r['simultaneous_95_interval_percentage_points'] for r in by_kind.values()]
    verdict = ('degradation_detected' if any(high < 0 for low, high in bounds) else
               'no_degradation_established' if all(low >= 0 for low, high in bounds) else 'inconclusive')
    return dict(protocol='paired_accuracy_v1', verdict=verdict,
        paired_quality_passed=verdict == 'no_degradation_established', noninferiority_margin_percentage_points=0.,
        benchmarks=by_kind, aggregate_observed_mix=comparison(records),
        limitations='Approximate paired score intervals assume independent items; aggregate assumes the observed '
        'benchmark mixture. One pair of runs cannot measure serving variability. A large McNemar p value does '
        'not establish non-inferiority. No nonzero loss allowance has been selected. Repeated runs of the same '
        'items must not be counted as additional independent items. This is functional proxy quality, not ADK task accuracy.')
