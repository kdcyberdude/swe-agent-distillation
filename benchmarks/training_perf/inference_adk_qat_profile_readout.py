"""Read native Torch kernel traces without counting CPU annotations as GPU time."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path


def union_us(intervals):
    total, end = 0., float('-inf')
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError('Negative kernel duration')
        total += max(0., stop - max(start, end))
        end = max(end, stop)
    return total


def group(name):
    lower = name.lower()
    if name.startswith('void marlin::Marlin<'):
        return 'marlin'
    if any(word in lower for word in ('attention', 'fmha', 'flash_fwd')):
        return 'attention'
    if any(word in lower for word in ('gemm', 'matmul')) and not lower.startswith('triton_'):
        return 'dense_gemm'
    return 'other'


def analyze(trace):
    events = trace['traceEvents']
    kernels = [e for e in events if e.get('cat') == 'kernel' and e.get('ph') == 'X']
    devices = {e['args']['device'] for e in kernels}
    if len(devices) != 1 or not kernels:
        raise ValueError('Require exactly one observed GPU per native worker trace')
    device = next(iter(devices))
    prop = next(p for p in trace['deviceProperties'] if p['id'] == device)
    intervals = [(e['ts'], e['ts'] + e['dur']) for e in kernels]
    busy = union_us(intervals)
    span = max(stop for _, stop in intervals) - min(start for start, _ in intervals)
    times, counts, groups = Counter(), Counter(), Counter()
    ops = {e.get('args', {}).get('External id'): e for e in events
           if e.get('cat') == 'cpu_op' and e.get('args', {}).get('External id')}
    shapes = defaultdict(lambda: dict(calls=0, kernel_us=0.))
    linked = 0
    for event in kernels:
        name, duration = event['name'], event['dur']
        times[name] += duration
        counts[name] += 1
        groups[group(name)] += duration
        op = ops.get(event['args'].get('External id'), {})
        if group(name) == 'marlin' and op.get('name') == '_C::marlin_gemm':
            dimensions = op.get('args', {}).get('Input Dims', [])
            if len(dimensions) > 4 and len(dimensions[0]) == 2 and len(dimensions[4]) == 2:
                m, k = dimensions[0]
                n = dimensions[4][-1]
                row = shapes[m, n, k]
                row['calls'] += 1
                row['kernel_us'] += duration
                linked += 1
    total = sum(times.values())
    if not total or span <= 0:
        raise ValueError('Empty or zero-duration trace')
    return dict(device=device, name=prop['name'], kernel_count=len(kernels),
        kernel_span_ms=span / 1000, kernel_union_ms=busy / 1000,
        kernel_union_fraction_of_span=busy / span, summed_kernel_ms=total / 1000,
        kernel_groups_percent={name: 100 * value / total for name, value in groups.items()},
        top_kernels=[dict(name=name, calls=counts[name], total_ms=value / 1000,
            mean_us=value / counts[name]) for name, value in times.most_common(12)],
        marlin_shape_linked_kernels=linked,
        marlin_shape_linked_fraction=linked / sum(counts[name] for name in counts if group(name) == 'marlin')
            if groups['marlin'] else None,
        linked_marlin_shapes=[dict(M=m, N=n, K=k, calls=row['calls'],
            kernel_ms=row['kernel_us'] / 1000)
            for (m, n, k), row in sorted(shapes.items(), key=lambda item: -item[1]['kernel_us'])])


def readout(directory):
    paths = sorted(directory.glob('*.pt.trace.json*'))
    rows = []
    for path in paths:
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt') as stream:
            row = analyze(json.load(stream))
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        rows.append(dict(trace=str(path), sha256=digest, **row))
    if len(rows) != 6 or {r['device'] for r in rows} != set(range(6)):
        raise ValueError('Require six complete distinct GPU0–5 worker traces')
    return dict(per_gpu=sorted(rows, key=lambda row: row['device']),
        scope='Bounded native Torch diagnostic. GPU kernel categories only; CPU annotations, '
              'runtime calls and GPU memcpy durations are not summed as compute. Union handles '
              'overlap. Kernel span is profiler-affected and does not establish whole-window '
              'utilization or MFU. Shape attribution covers only matched native external IDs; '
              'CUDA graph replay kernels may have no matching CPU shape. Device identity comes '
              'from actual kernel metadata, not filenames or the TP rank shared by DP workers.',
        sustained_MFU_qualified=False, quality_qualified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x') as stream:
        json.dump(readout(args.directory), stream, indent=2)
        stream.write('\n')
