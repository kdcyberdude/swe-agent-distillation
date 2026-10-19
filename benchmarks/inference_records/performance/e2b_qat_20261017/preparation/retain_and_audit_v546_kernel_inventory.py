"""Inventory named CUDA kernels inside the independently closed V319 capture."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import resource
import sqlite3
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from inference_adk_qat_profile_readout import group, union_us


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (4*2**30, 4*2**30))
    prep = BASE/'preparation/native_P16384_nsys5_fd_v546'
    closed = json.loads((prep/'closed_diagnostic_v546.json').read_text())
    assert closed['native_speculation_counter_evidence']['all_six_ranks_exercised']
    profile = closed['GPU_profile']
    database = Path(profile['database'])
    assert sha(database) == profile['sha256'] and database.stat().st_size == profile['bytes']
    lower, upper = profile['capture_interval_ns']
    kernel_intervals, graph_intervals = defaultdict(list), defaultdict(list)
    counts, durations, graphs, categories = defaultdict(Counter), defaultdict(Counter), Counter(), defaultdict(Counter)
    selection = Counter()
    with sqlite3.connect(f'file:{database.resolve()}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        names = dict(db.execute('select id,value from StringIds'))
        for table, intervals in [('CUPTI_ACTIVITY_KIND_KERNEL', kernel_intervals),
                                 ('CUPTI_ACTIVITY_KIND_GRAPH_TRACE', graph_intervals)]:
            fields = 'start,end,deviceId,demangledName' if table.endswith('_KERNEL') else 'start,end,deviceId'
            for row in db.execute(f'select {fields} from {table}'):
                assert row['end'] >= row['start']
                start, end = max(lower, row['start']), min(upper, row['end'])
                if end <= start:
                    selection[table+'_outside_capture'] += 1
                    continue
                if (start, end) != (row['start'], row['end']):
                    selection[table+'_clipped_at_edges'] += 1
                device = row['deviceId']
                intervals[device].append((start/1000, end/1000))
                if table.endswith('_KERNEL'):
                    name = names[row['demangledName']]
                    counts[device][name] += 1
                    durations[device][name] += (end-start)/1000
                    categories[device][group(name)] += (end-start)/1000
                else:
                    graphs[device] += 1
    expected = {row['device']: row for row in profile['per_gpu']}
    assert set(kernel_intervals) | set(graph_intervals) == set(expected)
    result = []
    for device, identity in sorted(expected.items()):
        total = sum(durations[device].values())
        result.append(dict(device=device, uuid=identity['uuid'],
            named_kernel_count=sum(counts[device].values()), graph_span_count=graphs[device],
            named_kernel_union_ms=union_us(kernel_intervals[device])/1000,
            graph_span_union_ms=union_us(graph_intervals[device])/1000,
            summed_named_kernel_ms=total/1000,
            name_heuristic_group_percent={name:100*duration/total for name,duration in categories[device].items()} if total else {},
            top_named_kernels=[dict(name=name, calls=counts[device][name], total_ms=duration/1000,
                mean_us=duration/counts[device][name]) for name,duration in durations[device].most_common(30)]))
    report = dict(passed=True, database=str(database), database_sha256=sha(database),
        capture_interval_ns=[lower, upper], capture_seconds=(upper-lower)/1e9,
        record_selection=dict(selection), per_gpu=result,
        source_sha256={str(path):sha(path) for path in (Path(__file__), prep/'closed_diagnostic_v546.json',
            ROOT/'benchmarks/training_perf/inference_adk_qat_profile_readout.py')},
        scope='Only named kernels and graph spans overlapping the audited actual capture interval. '
            'Each record is clipped to that interval. Named-kernel sums can overlap; graph spans '
            'can contain internal gaps and unnamed graph kernels. Their unions and sums are '
            'reported separately and must not be added as compute time. Name groups are descriptive '
            'heuristics, not target/draft/verification phase attribution. This short profiled '
            'interval is not a whole-window stage breakdown, achievable speedup, useful MFU '
            'or task-quality qualification.')
    audit = SimpleNamespace(RUN=Path(closed['run']),
        RECORD=BASE/'runs_native_P16384_nsys5_fd_v546'/Path(closed['run']).name)
    destination = audit.RECORD/'nsys_kernel_inventory_v546.json'
    with destination.open('x') as stream:
        stream.write(json.dumps(report, indent=2)+'\n')
    assert json.loads(destination.read_text()) == report
    print(json.dumps(dict(passed=True, GPUs=len(result), capture_seconds=report['capture_seconds'],
        report=str(destination), sha256=sha(destination))))
