"""Inspect host spans during gaps in retained GPU2 two-layer traces; no GPU work."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import resource
import time

from sft31_packed_overlap_trace_v2_readout import helpers, intersection


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(path, tools):
    events = list(tools.events(path))
    rois = [e for e in events if e.get('cat') == 'user_annotation'
            and e.get('name', '').startswith('overlap_ROI::')]
    assert len(rois) == 1
    roi = rois[0]
    low, high = roi['ts'], roi['ts'] + roi['dur']
    spans, activity = defaultdict(list), []
    for event in events:
        if event.get('ph') != 'X' or event.get('dur', 0) <= 0:
            continue
        start, end = event['ts'], event['ts'] + event['dur']
        category = event.get('cat')
        if category in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            assert event['args']['device'] == 2
            if min(high, end) > max(low, start):
                activity.append((max(low, start), min(high, end)))
        elif category in ('cpu_op', 'cuda_runtime', 'cuda_driver'):
            spans[(category, event['name'])].append((start, end))
    gaps, cursor = [], low
    for start, end in tools.merged(activity):
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if high > cursor:
        gaps.append((cursor, high))
    rows = [{'category': category, 'name': name, 'occurrences': len(intervals),
             'host_span_intersection_with_GPU_activity_gaps_ms':
             tools.union_us(intersection(intervals, gaps, tools.merged)) / 1000}
            for (category, name), intervals in spans.items()]
    rows.sort(key=lambda row: row['host_span_intersection_with_GPU_activity_gaps_ms'], reverse=True)
    copy_names = {'aten::copy_', 'aten::clone', 'aten::contiguous', 'aten::cat'}
    copies = [interval for (category, name), intervals in spans.items()
              if category == 'cpu_op' and name in copy_names for interval in intervals]
    return {'trace': str(path), 'trace_sha256': sha(path), 'ROI_ms': roi['dur'] / 1000,
            'recorded_GPU_activity_union_ms': tools.union_us(activity) / 1000,
            'no_recorded_GPU_activity_ms': tools.union_us(gaps) / 1000,
            'host_tensor_copy_spans_union_in_gaps_ms':
            tools.union_us(intersection(copies, gaps, tools.merged)) / 1000,
            'largest_five_gap_ms': sorted([(end-start)/1000 for start, end in gaps], reverse=True)[:5],
            'top_host_span_intersections': rows[:15]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started, tools = time.monotonic(), helpers()
    receipt = json.loads((args.job / 'receipt.json').read_text())
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    # Reuse interval helpers; test only the new complement and nested-span accounting.
    assert tools.union_us(intersection([(1, 5), (2, 4)], [(0, 2), (4, 7)], tools.merged)) == 2
    captures = []
    for mode in ('control', 'candidate'):
        for case in (1, 2):
            path = args.job / 'worker' / mode / f'rank2.case{case}.trace.json'
            captures.append({'mode': mode, 'case': case, **analyze(path, tools)})
    report = {'schema': 'sft31_retained_host_gap_readout_v1', 'status': 'RETAINED_DIAGNOSTIC_READ',
              'physical_GPU': 2, 'captures': captures,
              'scope': 'Selected process GPU2, two actual layers, original profiled cohort; no new runtime or speed comparison.',
              'interpretation': 'Host tensor copying/layout spans coincide with substantial gaps in recorded GPU activity. '
                                'This motivates testing exact GPU-side layout staging; it does not establish the full-update bottleneck.',
              'limitations': ['Host spans are inclusive and nested; top rows must not be added. The copy-span union removes their overlap.',
                             'A span may include CPU work, a wait, or profiler cost. No retained shapes distinguish every CPU versus GPU copy.',
                             'Missing local GPU events do not prove all-GPU idleness or identify a cable/SM limitation.',
                             'Unprofiled whole-training gain, energy, numerical and quality qualification remain unmeasured.'],
              'source_sha256': {str(Path(__file__).resolve()): sha(Path(__file__)),
                                str(args.job / 'receipt.json'): sha(args.job / 'receipt.json')},
              'CPU_seconds': time.monotonic()-started,
              'CPU_peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'GPU_actions': 0}
    with args.output.open('x') as file:
        file.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'path': str(args.output), 'sha256': sha(args.output),
                      'CPU_seconds': report['CPU_seconds'],
                      'captures': [{k: row[k] for k in ('mode', 'case', 'no_recorded_GPU_activity_ms',
                                    'host_tensor_copy_spans_union_in_gaps_ms')} for row in captures]}))


if __name__ == '__main__':
    main()
