"""Conserve audited native work while describing the current useful-query mix."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def union(intervals):
    total, previous = 0, 0
    for left, right in sorted(intervals):
        total += max(0, right - max(left, previous)); previous = max(previous, right)
    return total / 1e9


def run(plan, output):
    for path, expected in plan['input_sha256'].items():
        assert sha(path) == expected, path
    results = []
    for cohort in plan['cohorts']:
        reference = json.loads(Path(cohort['per_gpu_audit']).read_text())
        window = json.loads(Path(cohort['window']).read_text())
        lo, hi = window['start_monotonic'] * 1e9, window['end_monotonic'] * 1e9
        ranks = []
        for native in reference['per_gpu']:
            assert sha(native['source']) == native['sha256']
            bins, lower, upper, header = {}, 0, 0, None
            with Path(native['source']).open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row['type'] == 'metadata':
                        assert header is None; header = row; continue
                    assert row['type'] == 'step' and row['start_ns'] <= row['end_ns']
                    left, right = row['start_ns'], row['end_ns']
                    if left >= hi or right <= lo:
                        continue
                    assert not row['invalid_requests']
                    upper += row['useful_matrix_flops']
                    if not lo <= left <= right <= hi:
                        continue
                    lower += row['useful_matrix_flops']
                    queries = row['queries']
                    name = next(name for limit, name in plan['query_bins'] if queries < limit)
                    group = bins.setdefault(name, dict(steps=0, useful_matrix_flops=0,
                        prefill_tokens=0, sampled_tokens=0, intervals=[], maximum_useful_queries=0))
                    group['steps'] += 1; group['useful_matrix_flops'] += row['useful_matrix_flops']
                    group['prefill_tokens'] += row['uncached_prefill_tokens']
                    group['sampled_tokens'] += row['sampled_tokens']
                    group['maximum_useful_queries'] = max(group['maximum_useful_queries'], queries)
                    group['intervals'].append((left, right))
            assert header['rank'] == native['rank']
            assert (lower, upper) == (native['lower_flops'], native['upper_flops'])
            assert sum(b['steps'] for b in bins.values()) == native['fully_contained_steps']
            assert sum(b['prefill_tokens'] for b in bins.values()) == native['uncached_prefill_tokens']
            assert sum(b['sampled_tokens'] for b in bins.values()) == native['sampled_tokens']
            all_intervals = [pair for group in bins.values() for pair in group['intervals']]
            for group in bins.values():
                group['CPU_interval_union_seconds'] = union(group.pop('intervals'))
                group['fraction_of_fully_contained_useful_flops'] = group['useful_matrix_flops'] / lower
            ranks.append(dict(rank=native['rank'], bins=bins, lower_flops=lower, upper_flops=upper,
                fully_contained_CPU_interval_union_seconds=union(all_intervals)))
        results.append(dict(label=cohort['label'], seconds=(hi-lo)/1e9, per_gpu=ranks))
    result = dict(passed=True, cohorts=results, input_sha256=plan['input_sha256'],
        query_bins=plan['query_bins'],
        scope='Useful committed-query bins, not admitted/scheduled token counts or exact budget-hit '
            'counts. CPU intervals enclose GPU work and can overlap; bin unions are not additive '
            'GPU phase fractions. Work/call boundaries and all per-GPU native lower/upper totals '
            'are conserved. No extrapolated larger-budget speedup, causal comparison, hardware '
            'ceiling, task-quality or sustained-MFU result.')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'query_mix.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); run(json.loads(args.plan.read_text()), args.output)
