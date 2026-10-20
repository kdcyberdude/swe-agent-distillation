"""Inventory actual CUDA graph-node kernels without host-launch gap attribution."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3

from inference_adk_qat_profile_readout import group, union_us

GEOMETRY = ('gridX','gridY','gridZ','blockX','blockY','blockZ','registersPerThread',
            'staticSharedMemory','dynamicSharedMemory','localMemoryPerThread')


def readout(database):
    selection = Counter()
    intervals, graph_intervals, other_intervals = (defaultdict(list) for _ in range(3))
    kinds, groups, durations, calls = (defaultdict(Counter) for _ in range(4))
    specs, spec_calls, pids = defaultdict(Counter),defaultdict(Counter),defaultdict(set)
    with sqlite3.connect(f'file:{database.resolve()}?mode=ro',uri=True) as db:
        db.row_factory = sqlite3.Row
        tables = {row[0] for row in db.execute("select name from sqlite_master where type='table'")}
        required = {'StringIds','ANALYSIS_DETAILS','TARGET_INFO_SESSION_START_TIME',
                    'TARGET_INFO_CUDA_DEVICE','CUPTI_ACTIVITY_KIND_KERNEL'}
        if not required <= tables: raise ValueError('Missing native node-trace schema')
        fields = {row[1] for row in db.execute('pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)')}
        if not {'graphId','graphNodeId',*GEOMETRY} <= fields:
            raise ValueError('Require recorded graph identities and kernel geometry')
        details = [dict(row) for row in db.execute('select * from ANALYSIS_DETAILS')]
        clocks = [dict(row) for row in db.execute('select * from TARGET_INFO_SESSION_START_TIME')]
        if len(details)!=1 or len(clocks)!=1: raise ValueError('Require one actual capture and clock origin')
        lower = details[0]['startTime']-clocks[0]['systemClockNs']
        upper = details[0]['stopTime']-clocks[0]['systemClockNs']
        if upper<=lower or upper-lower!=details[0]['duration']:
            raise ValueError('Invalid recorded capture interval')
        names = dict(db.execute('select id,value from StringIds'))
        devices = {}
        for device,uuid in db.execute('select gpuId,uuid from TARGET_INFO_CUDA_DEVICE'):
            if device in devices and devices[device]!=uuid: raise ValueError('Inconsistent GPU UUID')
            devices[device] = uuid

        def clipped(row):
            if row['deviceId'] not in devices: raise ValueError('Activity has no recorded GPU UUID')
            if row['end']<row['start']: raise ValueError('Negative CUDA activity duration')
            left,right = max(lower,row['start']),min(upper,row['end'])
            if right<=left:
                selection['outside_capture']+=1
                return None
            if (left,right)!=(row['start'],row['end']): selection['clipped_at_capture_edges']+=1
            return left/1000,right/1000

        if 'CUPTI_ACTIVITY_KIND_GRAPH_TRACE' in tables:
            for row in db.execute('select start,end,deviceId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE'):
                if clipped(row): raise ValueError('Whole-graph spans cannot establish node-only capture')
        for row in db.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL'):
            interval = clipped(row)
            if interval is None: continue
            device = row['deviceId'];name = names[row['demangledName']]
            gid,nid = row['graphId'],row['graphNodeId']
            if any(value is not None and (type(value) is not int or value<0) for value in (gid,nid)):
                raise ValueError('Invalid recorded graph identity')
            kind = ('graph' if gid and nid else 'non_graph' if gid==nid==0 else 'partial_or_missing_identity')
            intervals[device].append(interval)
            (graph_intervals if kind=='graph' else other_intervals)[device].append(interval)
            elapsed = interval[1]-interval[0]
            kinds[device][kind]+=1;groups[device][group(name)]+=elapsed
            durations[device][name]+=elapsed;calls[device][name]+=1
            key = (name,kind,*[row[field] for field in GEOMETRY])
            specs[device][key]+=elapsed;spec_calls[device][key]+=1
            pids[device].add(row['globalPid'])
        copies = defaultdict(list);copy_counts = defaultdict(Counter)
        for table in ('CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET'):
            if table not in tables: continue
            for row in db.execute(f'select start,end,deviceId from {table}'):
                interval = clipped(row)
                if interval:
                    copies[row['deviceId']].append(interval);copy_counts[row['deviceId']][table]+=1
    if not intervals or not any(row['graph'] for row in kinds.values()):
        raise ValueError('No recorded graph-node kernels inside capture')
    result = []
    for device in sorted(set(intervals)|set(copies)):
        total = sum(durations[device].values())
        activity = union_us(intervals[device]+copies[device])
        assert 0<=activity<=(upper-lower)/1000
        result.append(dict(device=device,uuid=devices[device],globalPids=sorted(pids[device]),
            kernel_records=sum(calls[device].values()),kernel_launch_kinds=dict(kinds[device]),
            kernel_union_ms=union_us(intervals[device])/1000,
            graph_node_kernel_union_ms=union_us(graph_intervals[device])/1000,
            other_kernel_union_ms=union_us(other_intervals[device])/1000,
            copy_memset_union_ms=union_us(copies[device])/1000,copy_memset_counts=dict(copy_counts[device]),
            activity_union_ms=activity/1000,activity_union_fraction_of_capture=activity*1000/(upper-lower),
            summed_named_kernel_ms=total/1000,
            name_heuristic_group_percent={name:100*value/total for name,value in groups[device].items()} if total else {},
            top_named_kernels=[dict(name=name,calls=calls[device][name],total_ms=value/1000,
                mean_us=value/calls[device][name]) for name,value in durations[device].most_common(30)],
            top_specializations=[dict(name=key[0],launch_kind=key[1],geometry=dict(zip(GEOMETRY,key[2:],strict=True)),
                calls=spec_calls[device][key],total_ms=value/1000,mean_us=value/spec_calls[device][key])
                for key,value in specs[device].most_common(30)]))
    with database.open('rb') as stream: digest = hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(passed=True,database=str(database),bytes=database.stat().st_size,sha256=digest,
        capture_details=details,capture_clocks=clocks,capture_interval_ns=[lower,upper],
        record_selection=dict(selection),per_gpu=result,
        scope='Recorded node-trace execution intervals only, clipped to actual capture. '
            'Whole-graph spans are rejected. Graph identities come from native graphId/graphNodeId; '
            'partial or missing identities remain visible. Kernel sums and category percentages '
            'can overlap and are not compute busy fractions. Geometry is recorded metadata, '
            'not measured residency, stalls or memory traffic. No API-correlation submission-gap, '
            'target/draft phase, unprofiled speedup, whole-window MFU or quality attribution. '
            'Graph/non-graph and copy unions overlap and must not be added.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'readout.json').write_text(json.dumps(readout(args.database),indent=2)+'\n')
