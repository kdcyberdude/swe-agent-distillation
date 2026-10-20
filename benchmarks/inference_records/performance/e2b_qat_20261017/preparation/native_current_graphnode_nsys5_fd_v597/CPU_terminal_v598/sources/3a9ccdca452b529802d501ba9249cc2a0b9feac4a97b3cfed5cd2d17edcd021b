"""Read process-scoped CUDA submission gaps from an actual Nsight SQLite export."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3

from inference_adk_qat_launch_gaps import analyze

ACTIVITY_TABLES = ('CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_GRAPH_TRACE',
                   'CUPTI_ACTIVITY_KIND_MEMCPY', 'CUPTI_ACTIVITY_KIND_MEMSET')
API_TABLES = ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER')
PID_MASK = 0xFFFFFFFFFF000000


def readout(database):
    with sqlite3.connect(f'file:{database.resolve()}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        tables = {row[0] for row in db.execute("select name from sqlite_master where type='table'")}
        names = dict(db.execute('select id,value from StringIds'))
        details = [dict(row) for row in db.execute('select * from ANALYSIS_DETAILS')]
        clocks = [dict(row) for row in db.execute('select * from TARGET_INFO_SESSION_START_TIME')]
        if len(details) != 1 or len(clocks) != 1:
            raise ValueError('Require one recorded capture interval and clock origin')
        lower = details[0]['startTime']-clocks[0]['systemClockNs']
        upper = details[0]['stopTime']-clocks[0]['systemClockNs']
        if upper <= lower or upper-lower != details[0]['duration']:
            raise ValueError('Invalid actual capture interval')
        selection = Counter()
        devices = {}
        for row in db.execute('select gpuId,uuid from TARGET_INFO_CUDA_DEVICE'):
            device, uuid = row
            if device in devices and devices[device] != uuid:
                raise ValueError('Inconsistent GPU identity in actual export')
            devices[device] = uuid
        runtimes = defaultdict(list)
        for table in API_TABLES:
            if table not in tables:
                continue
            for row in db.execute(f'select start,end,globalTid,correlationId,nameId from {table}'):
                if row['end'] < lower or row['start'] >= upper:
                    selection['API_records_outside_capture'] += 1
                    continue
                if row['globalTid'] is None or row['correlationId'] is None:
                    continue
                pid = row['globalTid'] & PID_MASK
                runtimes[pid].append(dict(cat='cuda_runtime', ph='X', name=names[row['nameId']],
                    ts=row['start']/1000, dur=(row['end']-row['start'])/1000,
                    tid=row['globalTid'], args=dict(correlation=(pid, row['correlationId']))))
        activities = defaultdict(list)
        categories = defaultdict(Counter)
        for table in ACTIVITY_TABLES:
            if table not in tables:
                continue
            for row in db.execute(f'select start,end,deviceId,globalPid,correlationId from {table}'):
                if row['deviceId'] not in devices:
                    raise ValueError('Activity has no recorded GPU UUID')
                if row['end'] < row['start']:
                    raise ValueError('Negative activity duration')
                start, end = max(lower, row['start']), min(upper, row['end'])
                if end <= start:
                    selection['activity_records_outside_capture'] += 1
                    continue
                if (start, end) != (row['start'], row['end']):
                    selection['activity_records_clipped_at_capture_edges'] += 1
                categories[row['deviceId']][table] += 1
                activities[row['deviceId']].append(dict(cat='kernel', ph='X', name=table,
                    ts=start/1000, dur=(end-start)/1000,
                    args=dict(correlation=(row['globalPid'], row['correlationId']))))
    if not activities:
        raise ValueError('No CUDA activity in actual export')
    per_gpu = []
    for device, events in sorted(activities.items()):
        pids = {event['args']['correlation'][0] for event in events}
        result = analyze(events + [event for pid in pids for event in runtimes[pid]])
        result.pop('activity_categories')
        per_gpu.append(dict(device=device, uuid=devices[device], activity_tables=dict(categories[device]),
            activity_union_fraction_of_span=result['activity_union_us']/result['span_us'], **result))
    with database.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(database=str(database), bytes=database.stat().st_size, sha256=digest,
        per_gpu=per_gpu, capture_details=details, capture_clocks=clocks,
        capture_interval_ns=[lower, upper], record_selection=dict(selection),
        scope='Only the recorded short CUDA trace. Runtime correlations are scoped by the full '
        'serialized process identity, following the installed NVIDIA report join mask. CUDA graphs '
        'count as whole graph activity spans, alongside kernels/copies/memsets; their union is not '
        'matrix-compute busy time. Historical/outside activity is excluded and overlapping activity '
        'is clipped to the actual capture interval. Gaps exclude leading/trailing capture edges. Pre-submission time '
        'ends at the matching API start. Ambiguous/unmatched/invalid-clock pairs receive zero '
        'attribution. These timings do not distinguish CPU computation, scheduling, I/O, or '
        'deliberate dependencies, and do not establish whole-window overhead or achievable MFU.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'readout.json').write_text(json.dumps(readout(args.database), indent=2)+'\n')
