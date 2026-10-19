"""Describe native speculative counters without crediting them as useful work."""
import math
import re


def native_counter_evidence(samples):
    ranks = []
    for rank in range(6):
        counters = {}
        for name in ('num_drafts', 'num_draft_tokens', 'num_accepted_tokens'):
            stem = 'vllm:spec_decode_'+name
            values = []
            for sample in samples:
                matches = [value for key, value in sample.get('metrics', {}).items()
                    if key.split('{')[0] in (stem, stem+'_total')
                    and re.search(r'(?:\{|,)engine="'+str(rank)+r'"(?:,|})', key)]
                if len(matches) > 1:
                    raise ValueError('Ambiguous native speculative counter series for one target rank')
                values.extend(matches)
            if (len(values) < 2 or any(not math.isfinite(value) or value < 0 for value in values)
                    or any(right < left for left, right in zip(values, values[1:]))):
                raise ValueError('Missing, reset or nonfinite native speculative counters')
            delta = values[-1]-values[0]
            if name != 'num_accepted_tokens' and delta <= 0:
                raise ValueError('Native speculation must execute on every rank inside the measured interval')
            counters[name] = dict(samples=len(values), first=values[0], last=values[-1], delta=delta)
        ranks.append(dict(rank=rank, counters=counters))
    return dict(all_six_ranks_exercised=True, per_rank=ranks,
        scope='Observed cumulative native speculative counter deltas within the measured interval. '
            'Descriptive execution evidence only; includes no committed-position reconciliation and '
            'cannot substitute for useful target FLOPs, emitted outputs, throughput or quality.')
