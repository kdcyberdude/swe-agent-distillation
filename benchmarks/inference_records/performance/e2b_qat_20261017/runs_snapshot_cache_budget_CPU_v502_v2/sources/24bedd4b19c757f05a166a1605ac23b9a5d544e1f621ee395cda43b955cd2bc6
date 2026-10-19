"""Recover admitted token budgets without crediting uncommitted speculative work."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

from inference_adk_query_mix_readout import sha, union


def scheduled_tokens(row, ceiling):
    values = [row['queries'], row['non_useful_scheduled_queries'], row['uncached_prefill_tokens']]
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError('Native query counters must be nonnegative integers')
    useful, unused, prefill = values
    if prefill > useful or useful + unused > ceiling:
        raise ValueError('Native query counters exceed their admitted budget')
    return useful + unused


def run(plan, output):
    for path, expected in plan['input_sha256'].items():
        assert sha(path) == expected, path
    # MTP4 inherits both accounting hooks unchanged; the exact frozen source
    # shows each request adds count either to unused or to q + (count - q).
    module = ast.parse(Path(plan['mtp_source']).read_text())
    for node in module.body:
        if isinstance(node, ast.ClassDef):
            assert not any(isinstance(n, ast.FunctionDef) and n.name in
                ('_update_after_schedule', 'update_from_output') for n in node.body)
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'CPU_tests.log').open('x') as log:
        subprocess.run([plan['uv_executable'], 'run', '--offline', '--no-project',
            '--with', 'pytest==' + plan['pytest_version'], '--python', sys.executable,
            'python', '-m', 'pytest', '-q',
            'benchmarks/training_perf/test_inference_adk_scheduled_budget_readout.py'],
            env=dict(os.environ, UV_CACHE_DIR=plan['pytest_cache'], PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'),
            stdout=log, stderr=subprocess.STDOUT, check=True)
    cohorts = []
    for cohort in plan['cohorts']:
        reference = json.loads(Path(cohort['per_gpu_audit']).read_text())
        window = json.loads(Path(cohort['window']).read_text())
        lo, hi = window['start_monotonic'] * 1e9, window['end_monotonic'] * 1e9
        ranks = []
        for native in reference['per_gpu']:
            assert sha(native['source']) == native['sha256']
            groups, lower, upper = {}, 0, 0
            with Path(native['source']).open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row['type'] == 'metadata':
                        assert row['committed_position_source_sha256'] == sha(plan['committed_source'])
                        assert row['source_sha256'] == sha(plan['mtp_source'])
                        continue
                    left, right = row['start_ns'], row['end_ns']
                    assert left <= right
                    if left >= hi or right <= lo: continue
                    assert not row['invalid_requests']
                    upper += row['useful_matrix_flops']
                    if not lo <= left <= right <= hi: continue
                    lower += row['useful_matrix_flops']
                    scheduled = scheduled_tokens(row, cohort['ceiling'])
                    name = 'at_cap' if scheduled == cohort['ceiling'] else 'below_cap'
                    g = groups.setdefault(name, dict(steps=0, useful_matrix_flops=0,
                        useful_queries=0, admitted_tokens=0, uncredited_scheduled_tokens=0,
                        prefill_tokens=0, sampled_tokens=0, intervals=[]))
                    g['steps'] += 1; g['useful_matrix_flops'] += row['useful_matrix_flops']
                    g['useful_queries'] += row['queries']; g['admitted_tokens'] += scheduled
                    g['uncredited_scheduled_tokens'] += row['non_useful_scheduled_queries']
                    g['prefill_tokens'] += row['uncached_prefill_tokens']
                    g['sampled_tokens'] += row['sampled_tokens']; g['intervals'].append((left, right))
            assert (lower, upper) == (native['lower_flops'], native['upper_flops'])
            assert sum(g['steps'] for g in groups.values()) == native['fully_contained_steps']
            assert sum(g['prefill_tokens'] for g in groups.values()) == native['uncached_prefill_tokens']
            assert sum(g['sampled_tokens'] for g in groups.values()) == native['sampled_tokens']
            for g in groups.values():
                assert g['admitted_tokens'] == g['useful_queries'] + g['uncredited_scheduled_tokens']
                g['CPU_interval_union_seconds'] = union(g.pop('intervals'))
                g['fraction_of_useful_flops'] = g['useful_matrix_flops'] / lower
            ranks.append(dict(rank=native['rank'], groups=groups, lower_flops=lower, upper_flops=upper))
        cohorts.append(dict(label=cohort['label'], ceiling=cohort['ceiling'], per_gpu=ranks))
    result = dict(passed=True, cohorts=cohorts, input_sha256=plan['input_sha256'],
        scope='Admitted-token recovery only. Uncredited slots include rejected, invalid, cancelled '
            'or unused work and earn no MFU; they are not physically executed GPU work. CPU interval '
            'unions overlap and are not additive GPU phase times. Exact original per-GPU useful-work '
            'totals remain unchanged. No larger-budget speedup, quality or sustained-MFU promotion.')
    (output / 'scheduled_budget.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); run(json.loads(args.plan.read_text()), args.output)
