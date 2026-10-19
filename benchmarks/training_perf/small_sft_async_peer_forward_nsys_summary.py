"""Summarize vendor NVTX projections and local GPU overlap; no MFU claim."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import statistics

from small_sft_head_pair_timeline import union

SCOPE = re.compile(r'(MLP_forward/tokens=(\d+)/chunk=(\d+)|MLP_VJP/tokens=(\d+))')


def scope(name):
    match = SCOPE.search(name)
    if match is None:
        return None
    return match[1], 'forward' if match[2] else 'backward', int(match[2] or match[4])


def describe(spans):
    if not spans:
        return dict(count=0, union_ms=0.)
    start, end = min(a for a, b in spans), max(b for a, b in spans)
    active = union(spans)
    return dict(count=len(spans), span_ns=[start, end], union_ms=active/1e6,
                summed_ms=sum(b-a for a, b in spans)/1e6, gaps_ms=(end-start-active)/1e6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stats', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report_paths = [args.stats/('report_'+name+'.csv') for name in
                    ('nvtx_gpu_proj_trace', 'cuda_kern_exec_trace_nvtx-name', 'cuda_gpu_trace_nvtx-name')]
    frames, threads = [], defaultdict(list)
    with report_paths[0].open() as handle:
        for row in csv.DictReader(handle):
            parsed = scope(row['Name'])
            if parsed is None:
                continue
            name, phase, tokens = parsed
            frame = dict(name=name, phase=phase, tokens=tokens, PID=int(row['PID']),
                         TID=int(row['TID']), range_id=row['RangeId'],
                         cpu_start=int(row['Orig Start (ns)']),
                         cpu_end=int(row['Orig Start (ns)'])+int(row['Orig Duration (ns)']),
                         projected_ns=[int(row['Projected Start (ns)']), int(row['Projected Start (ns)'])+int(row['Projected Duration (ns)'])],
                         GPU_ops=int(row['NumGPUOps']), kernels=[], queue_ns=[])
            frames.append(frame);threads[frame['PID'], frame['TID']].append(frame)
    assert frames
    for values in threads.values():
        values.sort(key=lambda f: f['cpu_start'])
        assert all(a['cpu_end'] <= b['cpu_start'] for a, b in zip(values, values[1:]))
    starts = {key: [f['cpu_start'] for f in values] for key, values in threads.items()}
    devices = {}
    with report_paths[1].open() as handle:
        for row in csv.DictReader(handle):
            pid, tid, device = (int(row[k]) for k in ('PID', 'TID', 'DevId'))
            assert pid not in devices or devices[pid] == device
            devices[pid] = device
            parsed = scope(row['Kernel Name'])
            if parsed is None:
                continue
            key = pid, tid
            at = int(row['API Start (ns)'])
            index = bisect_right(starts[key], at)-1
            assert index >= 0
            frame = threads[key][index]
            assert frame['name'] == parsed[0] and at+int(row['API Dur (ns)']) <= frame['cpu_end']
            begin, duration = int(row['Kernel Start (ns)']), int(row['Kernel Dur (ns)'])
            frame['kernels'].append((begin, begin+duration))
            if row['Queue Dur (ns)']:
                frame['queue_ns'].append(int(row['Queue Dur (ns)']))
    by_device = defaultdict(list)
    for frame in frames:
        frame['device'] = devices[frame['PID']]
        assert frame['kernels'], ('No vendor-correlated kernels', frame['name'])
        by_device[frame['device']].append(frame)
    assert set(by_device) == set(range(6))
    windows = {}
    for device, values in by_device.items():
        for phase in ('forward', 'backward'):
            selected = sorted((f for f in values if f['phase'] == phase), key=lambda f: f['cpu_start'])
            half = len(selected)//2
            expected = (210 if device in (2,3,4) else 105) if phase == 'forward' else (35 if device in (2,3,4) else 70)
            assert half == expected and len(selected) == 2*half
            assert [f['name'] for f in selected[:half]] == [f['name'] for f in selected[half:]]
            for index, frame in enumerate(selected):
                frame['cycle'] = index//half
                frame['role'] = 'peer' if device in (0,1,5) and frame['tokens'] == 12288 else 'own'
        measured = [f for f in values if f['cycle'] == 1]
        windows[device] = min(f['projected_ns'][0] for f in measured), max(f['projected_ns'][1] for f in measured)
    activities = defaultdict(list);groups = defaultdict(list);streams = defaultdict(set)
    gemms = defaultdict(lambda: dict(count=0, ns=0))
    with report_paths[2].open() as handle:
        for row in csv.DictReader(handle):
            device = int(re.search(r'\((\d+)\)$', row['Device'])[1])
            if device not in windows:
                continue
            start, duration = int(row['Start (ns)']), int(row['Duration (ns)'])
            left, right = windows[device]
            a, b = max(left, start), min(right, start+duration)
            if a >= b:
                continue
            activities[device].append((a,b))
            parsed = scope(row['Name'])
            if parsed:
                role = 'peer' if device in (0,1,5) and parsed[2] == 12288 else 'own'
                key = device, parsed[1], role
                groups[key].append((a,b))
                if row['GrdX']:streams[key].add(int(row['Strm']))
            else:
                groups[device, 'unscoped', 'NCCL' if 'nccl' in row['Name'].lower() else 'other'].append((a,b))
                if 'gemm' in row['Name'].lower() and row['GrdX']:
                    grid = tuple(int(row[k]) for k in ('GrdX','GrdY','GrdZ'))
                    value = gemms[device, row['Name'], grid]
                    value['count'] += 1;value['ns'] += b-a
    db = sqlite3.connect('file:'+str(args.stats/'trace.sqlite')+'?mode=ro', uri=True)
    sms = {int(i): int(n) for i,n in db.execute('SELECT id,smCount FROM TARGET_INFO_GPU WHERE id BETWEEN 0 AND 5')}
    rows = []
    for device, values in sorted(by_device.items()):
        measured = [f for f in values if f['cycle'] == 1]
        metrics = {}
        for phase, role in (('forward','own'),('forward','peer'),('backward','own'),('backward','peer')):
            selected = [f for f in measured if f['phase'] == phase and f['role'] == role]
            spans = [s for f in selected for s in f['kernels']]
            queues = [q for f in selected for q in f['queue_ns']]
            metrics[phase+'/'+role] = dict(frames=len(selected), **describe(spans),
                stream_ids=sorted(streams[device,phase,role]),
                queue_median_ms=statistics.median(queues)/1e6 if queues else None,
                queue_max_ms=max(queues)/1e6 if queues else None)
        own, peer = groups[device,'forward','own'], groups[device,'forward','peer']
        top = sorted(((name, grid, v) for (d,name,grid),v in gemms.items() if d == device), key=lambda r:r[2]['ns'], reverse=True)[:20]
        rows.append(dict(device=device, SMs=sms[device], region='First MLP forward GPU op through last MLP VJP GPU op of measured cycle; excludes update edges.',
            local_GPU=describe(activities[device]), MLP=metrics,
            forward_own_peer_overlap_ms=(union(own)+union(peer)-union(own+peer))/1e6,
            NCCL=describe(groups[device,'unscoped','NCCL']),
            unscoped_other=describe(groups[device,'unscoped','other']),
            unscoped_GEMMs=[dict(name=name,grid=grid,count=v['count'],total_ms=v['ns']/1e6,
                CTAs=grid[0]*grid[1]*grid[2],less_than_one_CTA_per_SM=grid[0]*grid[1]*grid[2]<sms[device]) for name,grid,v in top]))
    for frame in frames:
        frame['kernel_activity'] = describe(frame.pop('kernels'))
        q = frame.pop('queue_ns')
        frame['queue_median_ms'] = statistics.median(q)/1e6 if q else None
        frame['queue_max_ms'] = max(q)/1e6 if q else None
    result = dict(passed=True,rows=rows,frames=frames,
        evidence_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in report_paths},
        scope='Vendor launch-correlated local timing. Cycle names/counts must repeat exactly; all scoped kernels attributed. Interval unions avoid overlap double counts. Queue duration does not establish data readiness, GPU idle or starvation. No cross-device causal clock calibration, full-update throughput, occupancy qualification or MFU claim. A grid with fewer CTAs than SMs bounds that kernel alone; other concurrent kernels may occupy remaining SMs.')
    with args.output.open('x') as handle:handle.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,rows=rows)))


if __name__ == '__main__':
    main()
