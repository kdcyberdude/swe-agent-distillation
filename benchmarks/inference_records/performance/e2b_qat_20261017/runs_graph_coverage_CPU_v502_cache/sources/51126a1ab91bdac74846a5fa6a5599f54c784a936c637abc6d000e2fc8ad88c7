"""Bound native graph coverage from audited admitted-token counters and source."""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

from inference_adk_query_mix_readout import sha, union
from inference_adk_scheduled_budget_readout import scheduled_tokens


def native_compatible(path):
    node = next(n for n in ast.parse(Path(path).read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == '_is_compatible')
    for arg in node.args.args: arg.annotation = None
    node.returns = None
    code = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    namespace = {}; exec(compile(code, str(path), 'exec'), namespace)
    return namespace['_is_compatible']


def category(row, ceiling, graph_limit):
    count = scheduled_tokens(row, ceiling)
    if row['uncached_prefill_tokens']:
        return 'with_committed_prefill'
    return 'no_committed_prefill_above_limit' if count > graph_limit else 'no_committed_prefill_within_limit'


def run(plan, output):
    for path, digest in plan['source_sha256'].items(): assert sha(path) == digest, path
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'CPU_tests.log').open('x') as log:
        subprocess.run([sys.executable, '-m', 'unittest',
            'benchmarks.training_perf.test_inference_adk_graph_coverage_readout'],
            stdout=log, stderr=subprocess.STDOUT, check=True)
    logtext = Path(plan['native_log']).read_text()
    lists = re.findall(r'[\"\']?cudagraph_capture_sizes[\"\']?\s*[:=]\s*(\[[^\]]*\])', logtext)
    sizes = [ast.literal_eval(s) for s in lists]; assert sizes and all(s == sizes[0] for s in sizes)
    limit = max(sizes[0]); assert limit == 512
    reference = json.loads(Path(plan['per_gpu_audit']).read_text())
    window = json.loads(Path(plan['window']).read_text())
    lo, hi = window['start_monotonic']*1e9, window['end_monotonic']*1e9
    ranks = []
    for original in reference['per_gpu']:
        assert sha(original['source']) == original['sha256']
        lower = upper = 0; bins = {}
        with Path(original['source']).open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['type'] == 'metadata': continue
                left, right = row['start_ns'], row['end_ns']; assert left <= right
                if left >= hi or right <= lo: continue
                assert not row['invalid_requests']; upper += row['useful_matrix_flops']
                if not lo <= left <= right <= hi: continue
                lower += row['useful_matrix_flops']; tag = category(row, plan['admitted_ceiling'], limit)
                group = bins.setdefault(tag, dict(steps=0, useful_flops=0, sampled_tokens=0,
                    prefill_tokens=0, maximum_admitted_tokens=0, intervals=[]))
                group['steps'] += 1; group['useful_flops'] += row['useful_matrix_flops']
                group['sampled_tokens'] += row['sampled_tokens']; group['prefill_tokens'] += row['uncached_prefill_tokens']
                group['maximum_admitted_tokens'] = max(group['maximum_admitted_tokens'],
                    scheduled_tokens(row, plan['admitted_ceiling']))
                group['intervals'].append((left,right))
        assert (lower,upper) == (original['lower_flops'],original['upper_flops'])
        assert sum(g['steps'] for g in bins.values()) == original['fully_contained_steps']
        assert sum(g['sampled_tokens'] for g in bins.values()) == original['sampled_tokens']
        assert sum(g['prefill_tokens'] for g in bins.values()) == original['uncached_prefill_tokens']
        for group in bins.values():
            group['CPU_interval_union_seconds'] = union(group.pop('intervals'))
            group['fraction_of_useful_flops'] = group['useful_flops']/lower
        ranks.append(dict(rank=original['rank'], bins=bins))
    result = dict(passed=True, captured_sizes=sizes[0], maximum_captured_tokens=limit, per_gpu=ranks,
        source_sha256=plan['source_sha256'],
        scope='Above-limit admitted batches cannot match a captured descriptor: native compatibility '
            'requires desc.num_tokens >= batch tokens. No committed prefill does not prove all '
            'scheduled slots were decode; uncredited slots can include cancellation. Within-limit '
            'counts do not prove a replay, and640-token candidate coverage depends on other guards. '
            'Overlapping CPU intervals are not GPU phase times or removable time. Original useful '
            'work and all per-GPU totals remain unchanged; no speedup, quality or sustained-MFU claim.')
    (output / 'graph_coverage.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'source_sha256'},indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
