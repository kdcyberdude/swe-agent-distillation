"""Bounded-memory CPU streaming summary of one GSPO Chrome trace.

Run with uv --with ijson. Inclusive CPU/API durations can overlap; kernel sums
are diagnostic and do not establish useful MFU, DRAM bytes or board energy.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def summarize(path):
    import ijson
    path = Path(path)
    totals, categories = Counter(), Counter()
    copies = Counter()
    groups = defaultdict(lambda: [0, 0.])
    low, high, events = float('inf'), -float('inf'), 0
    with path.open('rb') as stream:
        for event in ijson.items(stream, 'traceEvents.item'):
            events += 1
            category = event.get('cat', '')
            categories[category] += 1
            if event.get('ph') != 'X' or 'dur' not in event:
                continue
            duration = float(event['dur'])
            totals[category] += duration / 1e6
            if category not in ('kernel', 'gpu_memcpy', 'cuda_runtime', 'cuda_driver', 'cpu_op'):
                continue
            name = event.get('name', '')
            row = groups[category, name]
            row[0] += 1
            row[1] += duration / 1e6
            if category in ('kernel', 'gpu_memcpy'):
                start = float(event['ts'])
                low, high = min(low, start), max(high, start+duration)
            if category == 'gpu_memcpy':
                arguments = event.get('args', {})
                copies[name] += int(arguments.get('bytes', arguments.get('Bytes', 0)))
    result = dict(trace=str(path), trace_bytes=path.stat().st_size, events=events,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        category_events=dict(categories), inclusive_seconds_by_category=dict(totals),
        device_event_span_seconds=(high-low)/1e6 if high >= low else None,
        memcpy_bytes_by_name=dict(copies),
        scope='Instrumented single backward; inclusive sums may overlap; no useful-MFU or hardware-counter claim')
    for category in ('kernel', 'gpu_memcpy', 'cuda_runtime', 'cuda_driver', 'cpu_op'):
        result[category] = sorted([dict(name=name, calls=row[0], summed_seconds=row[1])
            for (kind, name), row in groups.items() if kind == category],
            key=lambda row: row['summed_seconds'], reverse=True)[:40]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.trace), indent=2, allow_nan=False)+'\n')
