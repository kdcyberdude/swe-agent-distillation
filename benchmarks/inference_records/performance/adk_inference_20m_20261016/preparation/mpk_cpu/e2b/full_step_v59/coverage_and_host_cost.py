"""Verify raw task coverage separately from timestamp qualification; measure CPU checks."""
import collections
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import statistics
import struct
import sys
import time

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
REC = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016'
PREP = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def main():
    run = ART / 'e2b_full_step_v59'
    spec = json.loads((ART / 'e2b_full_step_candidate_v59/spec.json').read_text())
    factory = json.loads(Path(spec['factory_spec']).read_text())
    stem = run / 'mpk/trace_position112'
    meta = json.loads(Path(str(stem) + '.profiler.json').read_text())
    raw = Path(str(stem) + '.profiler.bin').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta['raw_sha256']
    blocks = factory['num_workers'] + factory['num_local_schedulers'] // 4
    capacity = 2 * factory['profiler_events_per_block']
    assert struct.unpack_from('<II', raw) == (blocks, 1)
    assert len(raw) == 8 * (1 + blocks * capacity)
    names = {int(number): name for name, number in re.findall(r'\b(TASK_[A-Z0-9_]+)\s*=\s*(\d+)',
        Path(factory['task_registry_header_path']).read_text())}
    rows = []
    for block in range(blocks):
        pending = None
        last = -1
        zero_seen = False
        used = 0
        for slot in range(capacity):
            value = struct.unpack_from('<Q', raw, 8 * (1 + block + slot * blocks))[0]
            if not value:
                zero_seen = True
                continue
            assert not zero_seen
            used += 1
            tag, timestamp = value & 0xffffffff, value >> 32
            event, stream, kind, typ = tag >> 19, (tag >> 11) & 255, tag & 3, (tag >> 2) & 511
            assert stream == block and kind in (0, 1, 2) and typ in names
            if kind == 0:
                assert pending is None and event == last + 1
                pending = typ, event, timestamp
            elif kind == 1:
                assert pending is not None and pending[:2] == (typ, event)
                begin = pending[2]
                rows.append((typ, names[typ], block, 0, event, begin, timestamp, (timestamp - begin) & 0xffffffff))
                last, pending = event, None
            else:
                assert pending is None and event == last + 1
                rows.append((typ, names[typ], block, 0, event, timestamp, timestamp, 0))
                last = event
        assert pending is None and used < capacity
    graph = json.loads((run / 'mpk/task_graph_rank0.json').read_text())
    expected = collections.Counter(row['task_type'] for row in graph['all_tasks'] if row['task_type'] != 0)
    actual = collections.Counter(row[0] for row in rows if row[0] in expected)
    assert actual == expected
    with Path(str(stem) + '.csv').open() as stream:
        exported = [(int(row['task_type_id']), row['task_type_name'], *[int(row[key]) for key in
            ('block_idx', 'group_idx', 'event_no', 'begin_ts', 'end_ts', 'duration_ns')]) for row in csv.DictReader(stream)]
    assert collections.Counter(exported) == collections.Counter(rows)
    trace = module('coverage_trace_parser', ROOT / 'benchmarks/training_perf/mpk_staging/e2b/closed_audit_v9/audit.py')
    assert collections.Counter(trace.perfetto_events(str(stem) + '.perfetto-trace')) == collections.Counter(
        (row[1] + '_' + str(row[4]), row[5], row[6]) for row in rows)
    bridge = module('actual_binding_checker', Path(spec['bundle']) / 'bridge.py')
    bindings = json.loads((run / 'mpk/native_binding_manifest.json').read_text())['bindings']
    # Use the actual observed pointer/shape/stride metadata, without tensor/device access.
    values = {}
    for name, row in bindings.items():
        if name in ('token', 'logits_softcap'):
            continue
        element = {'torch.bfloat16': 2, 'torch.float32': 4, 'torch.int64': 8}[row['dtype']]
        values[name] = bridge.Binding(name, row['pointer'], row['root_storage_pointer'], row['storage_bytes'],
            row['pointer'] - row['root_storage_pointer'], tuple(row['shape']), tuple(row['stride']),
            element, row['dtype'], row['writable'], 'cuda', 0)
    seconds = []
    for _ in range(8):
        started = time.perf_counter()
        bridge.validate_bindings(values)
        seconds.append(time.perf_counter() - started)
    result = dict(task_coverage_passed=True, actual_model_task_counts=dict(actual),
        graph_task_entries=len(graph['all_tasks']), CSV_exact_raw_representation=True,
        Perfetto_exact_raw_representation=True, first_trace_host_bound_seconds=(meta['launch_completed_monotonic_ns'] - meta['launch_started_monotonic_ns']) / 1e9,
        timestamp_span_qualified=False, original_strict_trace_audit_passed=False,
        timing_limit='Only tags, pairing, counter capacity and task coverage are qualified. First host interval includes export and exceeds32-bit wrap limit; modular timestamps are not promoted to elapsed GPU time.',
        actual_metadata_bindings=len(values), CPU_alias_validation_seconds=seconds,
        CPU_alias_validation_median_seconds=statistics.median(seconds),
        CPU_scope='Actual recorded metadata and unchanged validation code only; excludes inspect_tensor and every GPU operation. Not a measured breakdown of model-step wall time.',
        source_sha256=sha(__file__), bridge_source_sha256=sha(Path(spec['bundle']) / 'bridge.py'),
        full_quality=False, speed_qualified=False)
    with (PREP / 'coverage_and_host_cost.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(task_coverage_passed=True, graph_task_entries=len(graph['all_tasks']),
        actual_metadata_bindings=len(values), CPU_validation_median_ms=1000 * statistics.median(seconds),
        timestamp_span_qualified=False, speed_qualified=False)))


if __name__ == '__main__':
    main()
