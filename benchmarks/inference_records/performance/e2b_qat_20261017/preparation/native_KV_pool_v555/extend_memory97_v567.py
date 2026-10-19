"""Resolve memory97 pool counts from audited fractions and the native DP total."""
import ast
from fractions import Fraction
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

PREP = Path(__file__).resolve().parent
BASE = PREP.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    bridge = read(PREP / 'capacity_proof_v557.json')
    assert bridge['passed'] and all(sha(Path(p)) == digest for p, digest in bridge['inputs_sha256'].items())
    for report in ['source_capture.json', 'aggregation_source_capture.json', 'pool_construction_source_capture.json']:
        assert all(sha(PREP / name) == row['sha256'] for name, row in read(PREP / report)['sources'].items())
    tree = ast.parse((PREP / 'block_pool.py').read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BlockPool')
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == 'get_usage')
    namespace = {}
    exec(compile('from __future__ import annotations\n' + ast.unparse(method), '<native-pool>', 'exec'), namespace)
    usage = namespace['get_usage']
    audit_path = BASE / 'preparation/native_prefill32768_mem97_fd_v550/closed_rejection_v560.json'
    audit = read(audit_path)
    assert audit['forensic_checks_completed'] and audit['qualification_rejected'] and not audit['ledger_valid']
    run = Path(audit['run'])
    record = BASE / 'runs_native_prefill32768_mem97_fd_v550' / run.name
    source = run / 'performance/server_metrics.jsonl'
    manifest = read(record / 'hardware_artifact_manifest.json')
    with source.open('rb') as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            configs = [dict(re.findall(r'(\w+)="([^"]*)"', key))
                       for key in row.get('metrics', {}) if key.startswith('vllm:cache_config_info{')]
            if configs:
                break
    assert {int(c['engine']) for c in configs} == set(range(6))
    totals = {int(c['num_gpu_blocks']) for c in configs}
    assert len(totals) == 1
    aggregate = totals.pop()
    assert 6 < aggregate < 1000000
    routes = sorted(audit['sampled_routes'], key=lambda r: r['rank'])
    assert [r['rank'] for r in routes] == list(range(6))
    points = [[r['kv_cache_usage_perc'][key] for key in ['first', 'last', 'min', 'max']] for r in routes]
    denominators = [math.lcm(*(Fraction(v).limit_denominator(1000000).denominator for v in values)) for values in points]
    gap = aggregate - sum(d + 1 for d in denominators)
    assert gap >= 0
    solutions = [offsets for offsets in product(*(range(gap // d + 1) for d in denominators))
                 if sum(d * offset for d, offset in zip(denominators, offsets)) == gap]
    assert len(solutions) == 1
    counts = [d * (offset + 1) + 1 for d, offset in zip(denominators, solutions[0])]
    assert sum(counts) == aggregate
    for count, values in zip(counts, points):
        assert [usage(SimpleNamespace(num_gpu_blocks=count,
            get_num_free_blocks=lambda n=round((1 - v) * (count - 1)): n)) for v in values] == values
    control, memory95 = bridge['cohorts']
    comparison = [dict(rank=rank, memory97_pool_blocks=count,
        delta_vs_valid_P16384_memory95_pct=100 * (count / control['per_gpu_pool_blocks'][str(rank)] - 1),
        delta_vs_rejected_P32768_memory95_pct=100 * (count / memory95['per_gpu_pool_blocks'][str(rank)] - 1))
        for rank, count in enumerate(counts)]
    result = dict(passed=True, aggregate_pool_blocks=aggregate, per_gpu_pool_blocks=counts,
        audited_points_per_rank=4, minimum_usable_denominators=denominators,
        integer_offset_solutions=solutions, all_audited_points_reproduced_exactly=True,
        unique_under_native_aggregate=True, comparison=comparison,
        inputs_sha256={str(p): sha(p) for p in [audit_path, PREP / 'capacity_proof_v557.json', Path(__file__)]},
        native_aggregate_input=dict(source=str(source), line_number=line_number,
            line_sha256=hashlib.sha256(line).hexdigest(),
            full_source_sha256_previously_verified_by_CPU560=manifest[str(source)]['sha256'],
            full_source_rehashed_in_this_extension=False), qualified_MFU_pct=None,
        scope='Four original audited usage points per rank plus the native DP aggregate uniquely '
              'resolve the integer-multiple ambiguity. Native FP64 rational separation and the '
              'scheduler-to-pool count path reuse the unchanged557proof. Counts include each '
              'null block and span hybrid groups; they are not homogeneous token/byte counts. '
              'No telemetry rescan, GPU probe, causal attribution, future memory-safety prediction '
              'or work/performance/quality promotion. The383invalid observations remain rejected.')
    with (PREP / 'memory97_capacity_v567.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(aggregate_pool_blocks=aggregate, per_gpu_pool_blocks=counts, comparison=comparison)))
