"""Read finalized current-control CUDA trace while combined retention is queued."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import resource
import signal
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parent
PREP = BASE/'native_P16384_nsys5_fd_v546'
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from inference_adk_qat_nsys_gaps import readout
from inference_adk_qat_profile_readout import group, union_us


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    signal.alarm(60)
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    inputs = json.loads((PREP/'closed_profile_inputs_v502_cache.json').read_text())
    database = Path(inputs['database'])
    assert sha(database) == inputs['database_sha256']
    profile = readout(database)
    lower, upper = profile['capture_interval_ns']
    counts, durations, categories = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    intervals = defaultdict(list)
    graphs = defaultdict(list)
    with sqlite3.connect(f'file:{database.resolve()}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        names = dict(db.execute('select id,value from StringIds'))
        for row in db.execute('select start,end,deviceId,demangledName from CUPTI_ACTIVITY_KIND_KERNEL'):
            start, end = max(lower, row['start']), min(upper, row['end'])
            if end <= start:
                continue
            device, name = row['deviceId'], names[row['demangledName']]
            duration = (end-start)/1000
            counts[device][name] += 1
            durations[device][name] += duration
            categories[device][group(name)] += duration
            intervals[device].append((start/1000, end/1000))
        for row in db.execute('select start,end,deviceId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE'):
            start, end = max(lower, row['start']), min(upper, row['end'])
            if end > start:
                graphs[row['deviceId']].append((start/1000, end/1000))
    inventory = []
    for row in profile['per_gpu']:
        device = row['device']
        total = sum(durations[device].values())
        inventory.append(dict(device=device, uuid=row['uuid'],
            named_kernel_union_ms=union_us(intervals[device])/1000,
            graph_span_union_ms=union_us(graphs[device])/1000,
            summed_named_kernel_ms=total/1000,
            name_heuristic_group_percent={name:100*value/total for name,value in categories[device].items()},
            top_named_kernels=[dict(name=name, calls=counts[device][name], total_ms=value/1000,
                mean_us=value/counts[device][name]) for name,value in durations[device].most_common(12)]))
    assert sha(database) == inputs['database_sha256']
    report = dict(passed=True, GPU_profile=profile, kernel_inventory=inventory,
        source_sha256={str(path):sha(path) for path in (Path(__file__),
            PREP/'closed_profile_inputs_v502_cache.json',
            ROOT/'benchmarks/training_perf/inference_adk_qat_nsys_gaps.py',
            ROOT/'benchmarks/training_perf/inference_adk_qat_launch_gaps.py',
            ROOT/'benchmarks/training_perf/inference_adk_qat_profile_readout.py')},
        scope='Read-only preview of the finalized actual five-second capture. Uses the unchanged '
              'process-scoped/clipped native trace reader and existing kernel-name groups. '
              'Named-kernel sums and graph/activity unions are separate overlapping observations. '
              'Graph internals remain unlabelled. Combined fresh captured-work, full attempt/source/'
              'hardware/quality closure is pending; no causal speedup or MFU/quality promotion.')
    with (PREP/'trace_preview_v502_cache.json').open('x') as stream:
        stream.write(json.dumps(report, indent=2)+'\n')
    print(json.dumps([dict(device=row['device'], activity_fraction=row['activity_union_fraction_of_span'],
        late_submission_fraction=row['submission_late_fraction_of_span'], matched=row['matched_activity_fraction'],
        invalid_clock_pairs=row['invalid_launch_clock_pairs'],
        named_groups=inventory[index]['name_heuristic_group_percent'],
        named_union_ms=inventory[index]['named_kernel_union_ms'],
        graph_union_ms=inventory[index]['graph_span_union_ms'])
        for index,row in enumerate(profile['per_gpu'])], indent=2))
