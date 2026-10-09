"""Bounded CPU augmentation of already-qualified selected AV rank traces."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import resource
import signal
import time

import e2b_sft_critical_path_profile_readout_v3_resume_20261008 as prior


def union(rows):
    result = []
    for start, end in sorted(rows):
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def overlap(left, right):
    a = b = 0
    result = 0.0
    while a < len(left) and b < len(right):
        result += max(0.0, min(left[a][1], right[b][1]) - max(left[a][0], right[b][0]))
        if left[a][1] <= right[b][1]:
            a += 1
        else:
            b += 1
    return result


def augment(cpu, kernels, runtime, copies):
    hosts = defaultdict(list)
    launches = defaultdict(list)
    for row in cpu:
        if row['external'] is not None:
            hosts[row['external']].append(row)
    for row in runtime:
        if row['correlation'] is not None:
            launches[row['correlation']].append(row)
    nccl = []
    collective_tokens = ('c10d', 'nccl', 'allreduce', 'all_reduce', 'reduce_scatter', 'allgather', 'all_gather', 'broadcast')
    for kernel in kernels:
        if 'nccl' not in kernel['name'].lower():
            continue
        h = hosts[kernel['external']]
        r = launches[kernel['correlation']]
        exact = (len(h) == len(r) == 1 and h[0]['pid'] == r[0]['pid']
                 and h[0]['external'] == r[0]['external'] == kernel['external'])
        collective = exact and any(s in h[0]['name'].lower() for s in collective_tokens)
        nccl.append({'kernel': kernel, 'unique_host_runtime_binding': exact,
                     'explicit_collective_host_operator': bool(collective),
                     'host': h[0] if len(h) == 1 else None, 'runtime': r[0] if len(r) == 1 else None})
    activity = [*kernels, *copies]
    merged = union([(e['start'], e['end']) for e in activity])
    prior.require(bool(merged), 'No retained device activity')
    gaps = []
    starts = defaultdict(list)
    for event in activity:
        starts[event['start']].append(event)
    for previous, following in zip(merged, merged[1:]):
        left, right = previous[1], following[0]
        next_events = starts[right]
        candidates = [launches[e['correlation']] for e in next_events]
        exact = (len(next_events) == 1 and len(candidates[0]) == 1
                 and candidates[0][0]['external'] == next_events[0]['external'])
        launch = candidates[0][0] if exact else None
        gaps.append({'start_us': left, 'end_us': right, 'duration_us': right-left,
                     'next_activity': next_events[0]['name'] if len(next_events) == 1 else None,
                     'unique_next_runtime': launch,
                     'before_next_launch_us': max(0.0, min(right, launch['start'])-left) if launch else None,
                     'classification': ('next_launch_started_after_gap_begin' if launch and launch['start'] > left
                                        else 'next_launch_already_started' if launch else 'unresolved_next_runtime')})
    nccl_union = union([(e['kernel']['start'], e['kernel']['end']) for e in nccl])
    other_union = union([(e['start'], e['end']) for e in activity if 'nccl' not in e['name'].lower()])
    return {'activity_window_us': [merged[0][0], merged[-1][1]],
            'all_device_activity_union_us': sum(b-a for a, b in merged),
            'device_activity_complement_us': sum(e['duration_us'] for e in gaps),
            'gap_count': len(gaps), 'largest_gaps': sorted(gaps, key=lambda e: -e['duration_us'])[:40],
            'gap_class_totals_us': {c: sum(e['duration_us'] for e in gaps if e['classification'] == c)
                                    for c in sorted({e['classification'] for e in gaps})},
            'NCCL_bindings': nccl, 'NCCL_interval_union_us': sum(b-a for a, b in nccl_union),
            'NCCL_overlapping_other_activity_us': overlap(nccl_union, other_union),
            'NCCL_only_interval_us': sum(b-a for a, b in nccl_union)-overlap(nccl_union, other_union),
            'scope': 'Within first-to-last retained device activity only; no initial/final complement or complete-update claim.',
            'limits': ['Complement and prelaunch adjacency do not establish removable host overhead or necessary dependency waits.',
                       'NCCL intervals include communication and possible peer waits; no wire-byte or cross-rank wait decomposition.',
                       'Explicit collective binding is separate from the unchanged module attribution gates.']}


def selfcheck():
    assert union([(1, 5), (3, 7), (9, 10)]) == [[1, 7], [9, 10]]
    assert overlap([[1, 7], [9, 10]], [[3, 4], [6, 12]]) == 3
    row = dict(index=0, name='c10d::allreduce_', pid=42, thread=42, start=1, end=2,
               duration=1, external=7, correlation=8, category='cpu_op', device=None, stream=None)
    kernel = {**row, 'name': 'ncclKernel_AllReduce', 'start': 3, 'end': 6, 'duration': 3}
    runtime = {**row, 'category': 'cuda_runtime'}
    result = augment([row], [kernel], [runtime], [])
    assert result['NCCL_bindings'][0]['explicit_collective_host_operator'] is True
    assert augment([row, row], [kernel], [runtime], [])['NCCL_bindings'][0]['unique_host_runtime_binding'] is False
    assert augment([row], [kernel], [{**runtime, 'external': 9}], [])['NCCL_bindings'][0]['unique_host_runtime_binding'] is False
    assert augment([{**row, 'name': 'aten::mm'}], [kernel], [runtime], [])['NCCL_bindings'][0]['explicit_collective_host_operator'] is False
    return 6


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true'); p.add_argument('--selfcheck', action='store_true')
    p.add_argument('--plan', type=Path); p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.selfcheck:
        print(json.dumps({'checks': selfcheck(), 'framework_GPU_calls': 0})); return
    if not args.run:
        print('{"default_off":true}'); return
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    began = time.monotonic(); signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU110s')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    plan = prior.read(args.plan)
    prior.require(plan['dispatch_admitted'] is True and plan['default_off'] is False
                  and len(os.sched_getaffinity(0)) == 1 and not os.environ.get('CUDA_VISIBLE_DEVICES')
                  and args.output.parent.is_dir() and not args.output.exists(), 'Exact fresh CPU1 output/authority required')
    for path, digest in plan['source_sha256'].items():
        prior.require(prior.sha(path) == digest, 'Pinned source or immutable retained artifact changed: '+path)
    result = []
    for item in plan['ranks']:
        old = prior.read(item['earned_readout']); companion = prior.read(item['companion'])
        prior.require(old['status'] == 'SOURCE_AND_TRAJECTORY_ADMITTED_CAUSAL_PROFILE_ANALYZED'
                      and old['all6_runtime_source_and_closed_guards_pass'] is True
                      and old['rank'] == companion['rank'] == item['rank']
                      and old['trace_sha256'] == prior.sha(item['trace'])
                      and old['module_companion_sha256'] == prior.sha(item['companion']), 'Reuse only unchanged earned trace identity')
        cpu, kernels, runtime, flows, copies, counts = prior.compact_events(prior.trace_events(item['trace']), companion['pid'])
        unchanged = prior.causal_profile(cpu, kernels, runtime, flows, companion)
        prior.require(unchanged == old['profile'] and counts == old['raw_event_counts'], 'Original attribution results changed')
        result.append({'rank': item['rank'], 'original_attribution_gates_unchanged': unchanged['coverage'],
                       'trace_sha256': old['trace_sha256'], **augment(cpu, kernels, runtime, copies)})
    value = {'schema': 'selected_AV_retained_trace_interval_augmentation_v1', 'status': 'RETAINED_TRACE_IDENTITIES_AND_ORIGINAL_ATTRIBUTION_REPRODUCED',
             'ranks': result, 'controlled_speed_quality_or_hardware_claim': False,
             'CPU': {'seconds': time.monotonic()-began, 'affinity': sorted(os.sched_getaffinity(0)),
                     'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}}
    prior.require(value['CPU']['seconds'] <= 110 and value['CPU']['peak_RSS_bytes'] <= 2*2**30, 'Original CPU cap')
    with args.output.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.write('\n')
    prior.require(args.output.stat().st_size <= 32*2**20, 'Output32MiB cap')
    signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
