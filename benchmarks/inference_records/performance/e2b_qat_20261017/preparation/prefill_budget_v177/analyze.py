"""Read original GPU traces to bound a fixed-work prefill-speedup scenario."""
from collections import defaultdict
import gc
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
PROFILE = HERE.parent / 'native_ram188_profile100_w240_m120_v40'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def scenario(fraction, speedup):
    return 1 / (1 - fraction + fraction / speedup)


def analyze(row, speedup):
    path = Path(row['trace'])
    if sha(path) != row['sha256']:
        raise ValueError('Original trace hash changed')
    with gzip.open(path, 'rt') as stream:
        trace = json.load(stream)
    kernels = [e for e in trace['traceEvents'] if e.get('cat') == 'kernel' and e.get('ph') == 'X']
    ops = {e.get('args', {}).get('External id'): e for e in trace['traceEvents']
           if e.get('cat') == 'cpu_op' and e.get('args', {}).get('External id')}
    signatures = defaultdict(lambda: dict(head_sizes=set(), calls=0, us=0., linked=0))
    for event in kernels:
        if event['name'] != 'kernel_unified_attention':
            continue
        args = event['args']
        key = (args['shared memory'], tuple(args['block']), args['grid'][2])
        group = signatures[key]
        group['calls'] += 1
        group['us'] += event['dur']
        op = ops.get(args.get('External id'), {})
        dimensions = op.get('args', {}).get('Input Dims', [])
        if op.get('name') == 'vllm::unified_attention_with_output' and dimensions:
            if len(dimensions[0]) != 3 or dimensions[0][1] != 8:
                raise ValueError('Unexpected linked attention shape')
            group['head_sizes'].add(dimensions[0][2])
            group['linked'] += 1
    groups = []
    for (shared, block, grid_z), group in sorted(signatures.items()):
        if len(group['head_sizes']) > 1:
            raise ValueError('Ambiguous resource signature: mixed head sizes')
        groups.append(dict(shared_bytes=shared, block=block, grid_z=grid_z,
                           **{**group, 'head_sizes': sorted(group['head_sizes'])}))
    total = sum(e['dur'] for e in kernels)
    if len(kernels) != row['kernel_count'] or abs(total / 1000 - row['summed_kernel_ms']) > 1e-6:
        raise ValueError('Original kernel readout does not reconcile')
    attention = sum(group['us'] for group in groups)
    if abs(attention / total - row['kernel_groups_percent']['attention'] / 100) > 1e-12:
        raise ValueError('Attention duration does not reconcile with original categories')
    eligible_superset = sum(group['us'] for group in groups
                            if group['grid_z'] == 1 and group['head_sizes'] == [512])
    unknown_2d = sum(group['us'] for group in groups if group['grid_z'] == 1 and not group['head_sizes'])
    if unknown_2d:
        raise ValueError('Unmapped 2D attention prevents the declared split')
    return dict(device=row['device'], GPU=row['name'], trace=str(path), sha256=row['sha256'],
        kernel_count=len(kernels), groups=groups, summed_kernel_us=total,
        attention_fraction=attention / total,
        global_2d_fraction=eligible_superset / total,
        global_2d_fraction_of_attention=eligible_superset / attention,
        assumed_operation_speedup=speedup,
        global_2d_only_serial_kernel_speedup=scenario(eligible_superset / total, speedup),
        all_attention_serial_kernel_speedup=scenario(attention / total, speedup),
        zero_cost_all_attention_serial_kernel_speedup=1 / (1 - attention / total),
        original_kernel_union_fraction_of_trace_span=row['kernel_union_fraction_of_span'])


if __name__ == '__main__':
    breakdown = PROFILE / 'kernel_breakdown.json'
    native = PROFILE / 'closed_audit.json'
    inputs = {str(path): sha(path) for path in (breakdown, native)}
    operations = {}
    for architecture in ('sm120', 'sm89'):
        path = CAMPAIGN / f'runs_prefill_query_reuse_{architecture}_v159/closed_audit.json'
        receipt = json.loads(path.read_text())
        if not receipt['passed']:
            raise ValueError('Original operation gate failed')
        inputs[str(path)] = sha(path)
        operations[architecture] = max(receipt['median_native_over_candidate_range'])
    rows = []
    for row in json.loads(breakdown.read_text())['per_gpu']:
        rows.append(analyze(row, operations['sm120' if '5090' in row['name'] else 'sm89']))
        gc.collect()
        print(json.dumps({k: rows[-1][k] for k in ('device', 'global_2d_fraction',
                         'global_2d_only_serial_kernel_speedup', 'all_attention_serial_kernel_speedup')}), flush=True)
    result = dict(source_sha256=sha(Path(__file__)), input_sha256=inputs, per_gpu=rows,
        formula='speedup = 1 / (1 - affected_fraction + affected_fraction / operation_speedup)',
        method='Kernel durations only. Resource signatures inherit head size only when a native external-ID CPU shape witnesses it; 2D launch grid z=1. All wide-head 2D work is a superset of M32 eligibility because per-request max query length is not present in the trace.',
        assumptions='Illustrative serial fixed-work model using the best observed V159 median speedup for every eligible-superset kernel. Changes in overlap, host waits, scheduling, KV occupancy, workload mix and thermal behavior are excluded.',
        limits='V40 is an older profiled 120-second diagnostic. These calculations are not end-to-end speedup, an achieved MFU result, a forecast, or a bound on different workloads. No quality inference follows. The current local2D policy differs from V40, and native mixed/model validation remains pending.',
        decision='Keep M32 as a bounded candidate, but do not treat its operation speedup as a route to >50% MFU by itself. Requalify hardware first; then validate mixed shapes/native model and measure the serving feed/launch gaps and projections with matched useful work.')
    (HERE / 'readout.json').write_text(json.dumps(result, indent=2) + '\n')
