"""Launch-correlated operator shapes and enclosing MLP phase, without nested sums."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

from small_sft_async_peer_forward_nsys_summary import describe,scope


def kernel_key(device,start,duration,name):return device,int(start),int(duration),name


def operator_name(name):
    prefix,separator,kernel = name.rpartition('/')
    if not separator:return '(unannotated)',name
    prefix = re.sub(r',?\s+(?:stashed\s+)?seq\s*=\s*\d+','',prefix)
    return prefix,kernel


def join_launches(projections,launches):
    threads,frames = defaultdict(list),[]
    for row in projections:
        parsed = scope(row['Name'])
        if parsed is None:continue
        frame = dict(name=parsed[0],phase=parsed[1],tokens=parsed[2],PID=int(row['PID']),TID=int(row['TID']),
            cpu_start=int(row['Orig Start (ns)']),cpu_end=int(row['Orig Start (ns)'])+int(row['Orig Duration (ns)']),
            projected_ns=[int(row['Projected Start (ns)']),int(row['Projected Start (ns)'])+int(row['Projected Duration (ns)'])],
            kernels=[],legacy_kernels=[],nested_kernels=[])
        threads[frame['PID'],frame['TID']].append(frame);frames.append(frame)
    for values in threads.values():
        values.sort(key=lambda f:f['cpu_start'])
        assert all(a['cpu_end']<=b['cpu_start'] for a,b in zip(values,values[1:]))
    starts = {key:[f['cpu_start'] for f in values] for key,values in threads.items()}
    devices,joined = {},{}
    for row in launches:
        pid,tid,device = (int(row[k]) for k in ('PID','TID','DevId'))
        assert pid not in devices or devices[pid]==device
        devices[pid] = device
        parsed = scope(row['Kernel Name'])
        key = kernel_key(device,row['Kernel Start (ns)'],row['Kernel Dur (ns)'],row['Kernel Name'])
        assert key not in joined,('Ambiguous kernel identity',key)
        joined[key] = None
        thread = pid,tid
        if thread not in threads:
            assert parsed is None
            continue
        at = int(row['API Start (ns)']);index = bisect_right(starts[thread],at)-1
        if index<0:
            assert parsed is None
            continue
        frame = threads[thread][index]
        if at>=frame['cpu_end']:
            assert parsed is None
            continue
        assert at+int(row['API Dur (ns)'])<=frame['cpu_end']
        span = key[1],key[1]+key[2]
        frame['kernels'].append(span);joined[key] = frame
        if parsed:
            assert parsed[0]==frame['name']
            frame['legacy_kernels'].append(span)
        else:frame['nested_kernels'].append(span)
    for frame in frames:
        frame['device'] = devices[frame['PID']]
        assert frame['kernels'],('No vendor-correlated MLP launches',frame['name'])
    return frames,joined


def summarize(stats,*,require_shapes=False):
    paths = [stats/('report_'+name+'.csv') for name in ('nvtx_gpu_proj_trace','cuda_kern_exec_trace_nvtx-name','cuda_gpu_trace_nvtx-name')]
    with paths[0].open() as p,paths[1].open() as k:
        frames,joined = join_launches(csv.DictReader(p),csv.DictReader(k))
    assert {f['device'] for f in frames}==set(range(6))
    windows = {}
    for device in range(6):
        for phase in ('forward','backward'):
            values = sorted((f for f in frames if f['device']==device and f['phase']==phase),key=lambda f:f['cpu_start'])
            half = (210 if device in (2,3,4) else 105) if phase=='forward' else (35 if device in (2,3,4) else 70)
            assert len(values)==2*half and [f['name'] for f in values[:half]]==[f['name'] for f in values[half:]]
            for i,frame in enumerate(values):
                frame['cycle'] = i//half
                frame['role'] = 'peer' if device in (0,1,5) and frame['tokens']==12288 else 'own'
        measured = [f for f in frames if f['device']==device and f['cycle']==1]
        windows[device] = min(f['projected_ns'][0] for f in measured),max(f['projected_ns'][1] for f in measured)
    activities,groups,phases = defaultdict(list),defaultdict(list),defaultdict(list)
    seen,shape_counts = set(),defaultdict(int)
    with paths[2].open() as handle:
        for row in csv.DictReader(handle):
            device = int(re.search(r'\((\d+)\)$',row['Device'])[1])
            if device not in windows:continue
            begin,duration = int(row['Start (ns)']),int(row['Duration (ns)'])
            a,b = max(begin,windows[device][0]),min(begin+duration,windows[device][1])
            if a>=b:continue
            activities[device].append((a,b));name = row['Name']
            if row['GrdX']:
                key = kernel_key(device,begin,duration,name)
                assert key in joined and key not in seen,('Missing or duplicate launch identity',key)
                seen.add(key);frame = joined[key]
                phase = frame['phase']+'/'+frame['role'] if frame else 'outside_MLP'
                if frame:assert frame['cycle']==1
                operator,kernel = operator_name(name)
                shape_counts[device] += int('sizes =' in operator or 'shapes =' in operator)
            else:phase,operator,kernel = 'outside_MLP','(copy or other activity)',name
            phases[device,phase].append((a,b))
            groups[device,phase,operator,kernel].append((a,b))
    rows = []
    for device in range(6):
        if require_shapes:assert shape_counts[device]>0,('No operator input shapes',device)
        metrics,legacy,nested = {},{},{}
        for phase,role in (('forward','own'),('forward','peer'),('backward','own'),('backward','peer')):
            values = [f for f in frames if f['device']==device and f['cycle']==1 and f['phase']==phase and f['role']==role]
            spans = [s for f in values for s in f['kernels']]
            metrics[phase+'/'+role] = dict(frames=len(values),**describe(spans))
            legacy[phase+'/'+role] = dict(frames=len(values),**describe([s for f in values for s in f['legacy_kernels']]))
            nested[phase+'/'+role] = describe([s for f in values for s in f['nested_kernels']])
            assert metrics[phase+'/'+role]['count']==legacy[phase+'/'+role]['count']+nested[phase+'/'+role]['count']
        top = sorted([dict(phase=phase,operator=operator,kernel=kernel,**describe(spans))
            for (d,phase,operator,kernel),spans in groups.items() if d==device],key=lambda r:r['summed_ms'],reverse=True)
        rows.append(dict(device=device,window_ns=windows[device],local_GPU=describe(activities[device]),MLP=metrics,
            legacy_MLP=legacy,recovered_nested_MLP=nested,
            phase_activity={phase:describe(spans) for (d,phase),spans in phases.items() if d==device},
            shape_annotated_kernel_count=shape_counts[device],operator_kernels=top))
    return dict(passed=True,rows=rows,evidence_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        scope='MLP-centered measured-cycle windows exclude update edges. Every kernel joined by exact vendor device/start/duration/name identity and API-thread containment; each GPU activity counted once. Innermost operator labels and enclosing MLP phase retained independently; inclusive NVTX ranges are not summed. Phase/group unions may overlap each other. Instrumented timing only, no speedup/MFU/quality/hardware-limit or cross-device causal critical-path claim.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stats',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--require-shapes',action='store_true')
    args = parser.parse_args()
    result = summarize(args.stats,require_shapes=args.require_shapes)
    with args.output.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,rows=[dict(device=r['device'],shape_kernels=r['shape_annotated_kernel_count'],top=r['operator_kernels'][:8]) for r in result['rows']])))
