"""Correlate diagnostic head-pair CPU scopes, GPU activity and host GC."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import re


SAMPLE = re.compile(r'^(control_before|head_pair|control_after)/sample_[0-6]$')
SCOPES = ('own8.', 'local7.', 'remote1.', 'peer.')
GPU_CATEGORIES = ('kernel', 'gpu_memcpy', 'gpu_memset')


def union(spans):
    end = None
    total = 0.
    for a, b in sorted(spans):
        total += b-a if end is None else max(0., b-max(a, end))
        end = b if end is None else max(end, b)
    return total


def span(event):
    return event['ts'], event['ts']+event['dur']


def analyze(trace, report):
    events = trace['traceEvents']
    frames = {}
    threads = defaultdict(list)
    external = {}
    correlations = {}
    for event in events:
        if event.get('ph') == 'X' and event.get('cat') in (
                'cpu_op', 'user_annotation', 'cuda_runtime', 'cuda_driver'):
            threads[(event['pid'], event['tid'])].append(event)
    for thread in threads.values():
        stack = []
        for event in sorted(thread, key=lambda e: (e['ts'], -e['dur'])):
            while stack and span(stack[-1])[1] < span(event)[1]:
                stack.pop()
            stack.append(event)
            frame = next((e for e in reversed(stack) if SAMPLE.fullmatch(e['name'])), None)
            if frame is None:
                continue
            name = frame['name']
            row = frames.setdefault(name, dict(cpu=frame, calls=[], gpu=[]))
            row['calls'].append(event)
            scope = next((e['name'] for e in reversed(stack)
                          if e['name'].startswith(SCOPES)), None)
            context = (name, scope)
            args = event.get('args', {})
            if 'External id' in args:
                external[args['External id']] = context
            if 'correlation' in args:
                correlations[args['correlation']] = context
    assert len(frames) == 21, ('Expected all three seven-sample cases', len(frames))
    unmapped = []
    for event in events:
        if event.get('ph') != 'X' or event.get('cat') not in GPU_CATEGORIES:
            continue
        args = event.get('args', {})
        context = external.get(args.get('External id')) or correlations.get(args.get('correlation'))
        if context:
            frames[context[0]]['gpu'].append((event, context[1]))
        else:
            unmapped.append(event)
    anchors = [e for e in events if e.get('ph') == 'X'
               and e.get('name') == 'diagnostic.host_clock_anchor']
    assert len(anchors) == 1
    anchor = anchors[0]
    before, after = (report['clock_anchor'][key]/1000 for key in ('before_ns', 'after_ns'))
    interval = [span(anchor)[1]-after, anchor['ts']-before]
    assert interval[0] <= interval[1]
    offset = sum(interval)/2
    starts = {}
    gc_spans = []
    for event in report['gc_events']:
        generation = event['generation']
        if event['phase'] == 'start':
            starts[generation] = event['monotonic_ns']/1000+offset
        elif event['phase'] == 'stop' and generation in starts:
            gc_spans.append((starts.pop(generation), event['monotonic_ns']/1000+offset))
    rows = []
    for name, frame in sorted(frames.items(), key=lambda item: item[1]['cpu']['ts']):
        activity = frame['gpu']
        assert activity, ('No correlated GPU activity', name)
        all_spans = [span(e) for e, scope in activity]
        start, end = min(a for a, b in all_spans), max(b for a, b in all_spans)
        comm = [span(e) for e, scope in activity if 'nccl' in e['name'].lower()]
        compute = [span(e) for e, scope in activity if 'nccl' not in e['name'].lower()]
        scopes = defaultdict(list)
        for event, scope in activity:
            scopes[scope or 'unscoped'].append(span(event))
        cpu_start, cpu_end = span(frame['cpu'])
        gaps = []
        cursor = start
        for a, b in sorted(all_spans):
            if a > cursor:
                gaps.append([cursor, a])
            cursor = max(cursor, b)
        rows.append(dict(
            sample=name, cpu_scope_us=[cpu_start, cpu_end],
            gpu_span_us=[start, end], gpu_active_us=union(all_spans),
            gpu_gaps_us=end-start-union(all_spans),
            largest_gpu_gaps_us=sorted(gaps, key=lambda s: s[1]-s[0], reverse=True)[:5],
            NCCL_union_us=union(comm), non_NCCL_union_us=union(compute),
            overlap_us=union(comm)+union(compute)-union(all_spans),
            provider_union_us={scope: union(spans) for scope, spans in scopes.items()},
            gc_overlap_us=union([(max(a, cpu_start), min(b, cpu_end))
                                 for a, b in gc_spans if a < cpu_end and b > cpu_start]),
            long_cpu_calls=[dict(name=e['name'], category=e['cat'], span_us=span(e))
                            for e in sorted(frame['calls'], key=lambda e: e['dur'], reverse=True)[:12]],
            long_gpu_activities=[dict(name=e['name'], category=e['cat'], scope=scope,
                                     span_us=span(e), args=e.get('args', {}))
                                 for e, scope in sorted(activity, key=lambda item: item[0]['dur'], reverse=True)[:8]],
            unmapped_GPU_in_span=[dict(name=e['name'], category=e['cat'], span_us=span(e))
                                  for e in unmapped if span(e)[0] < end and span(e)[1] > start],
        ))
    return dict(rank=report['rank'], CPU_trace_minus_monotonic_us=interval,
                unmatched_GC_starts=starts, rows=rows)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(2**20):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    evidence = {}
    for rank in (0, 2):
        report_path = args.profile/f'rank{rank}.json'
        trace_path = args.profile/f'rank{rank}.trace.json'
        report = json.loads(report_path.read_text())
        assert report['rank'] == rank and report['diagnostic_timing']
        result = analyze(json.loads(trace_path.read_text()), report)
        for row in result['rows']:
            case, sample = row['sample'].split('/sample_')
            timing = next(p for p in report['cases'][case]['per_rank'] if p['rank'] == rank)
            row['unmodified_timing_boundaries'] = timing['samples'][int(sample)]
            row['pair_max_wall_seconds'] = report['cases'][case]['pair_max_wall_seconds'][int(sample)]
        rows.append(result)
        evidence.update({str(path): sha(path) for path in (report_path, trace_path)})
    result = dict(passed=True, ranks=rows, evidence_sha256=evidence,
                  source_sha256=sha(Path(__file__)),
                  scope='Diagnostic profiler evidence only. External-id/correlation joins attribute GPU activity to CPU launch scopes; CPU call durations are not device waits. Union intervals avoid double counting overlapping NCCL/compute. GC uses a bounded constant CPU-clock offset. Cross-device GPU clocks are not calibrated; no cross-device timing causality, performance promotion, full-model or MFU claim.')
    with args.output.open('x') as handle:
        handle.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(passed=True, ranks=[dict(rank=r['rank'], rows=[{
        key: row[key] for key in ('sample', 'gpu_active_us', 'gpu_gaps_us', 'NCCL_union_us', 'non_NCCL_union_us', 'gc_overlap_us')}
        for row in r['rows']]) for r in rows])))


if __name__ == '__main__':
    main()
