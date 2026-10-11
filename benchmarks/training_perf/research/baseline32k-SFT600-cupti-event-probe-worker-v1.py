"""Default-off, source-bound event-only CUPTI clock witness on one leased GPU."""
import argparse
import ctypes
import importlib.util
import math
import os
from pathlib import Path
import signal
import sys
import time
from types import FunctionType
import uuid

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-SFT600-cupti-event-'
PREP = HERE / (PREFIX + 'PREP-v1.json')
AP = HERE / (PREFIX + 'admitted-v1.json')
ENTRY = Path(__file__).resolve()
HELPER = HERE / (PREFIX + 'helper-v1.so')
spec = importlib.util.spec_from_file_location('event_probe_native_source_guards', HERE / 'baseline32k-large-sft-sustained-worker-v1.py')
native = importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
ROOT, require, read, write, sha = native.ROOT, native.require, native.read, native.write, native.sha
OPERATION = dict(kind='CUDA_event_only_clock_witness', event_pairs_per_rank=16,
    host_sleep_ms=[1,5,10,25,50,100,250,500]*2, timestamp_callback='CLOCK_MONOTONIC',
    activity_kinds=[36], event_callbacks='runtime_and_driver_Record_WithFlags_and_ptsz_only',
    tensors=False, framework=False, model=False, kernel_trace=False, HES=False, PM=False,
    added_CUDA_fences=0, elapsed_absolute_tolerance_ns=2000, elapsed_relative_tolerance_ppm=50,
    timestamp_placement='unknown_until_actual_host_enqueue_query_complete_witness',
    qualifies='only_observed_event_clock_probe_not_full600_or_observer_overhead')
COST = dict(worker_seconds=35, controller_seconds=40, cpu_threads=8, host_max_ram_gib=8,
    incremental_GPU_memory_MiB={str(i):256 for i in range(6)}, output_reserve_bytes=16*2**20)


def validate_plan(prep, plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True,
        'Explicit existing root admission; default PREP never executes')
    require(set(plan) == set(prep) | {'root_admission'}
        and all(plan[k] == v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')),
        'Exact protected event/API/source/resources and all6 identities')
    require(plan['operation'] == OPERATION and plan['cost'] == COST and plan['timeout_seconds'] == 45
        and len(plan['GPU_UUIDs']) == len(set(plan['GPU_UUIDs'])) == 6,
        'Fixed all6 event-only45/40/35 capacity; no framework/model/PM')
    admission = plan['root_admission']
    require(set(admission) == {'review','attempt_id','admitted'} and admission['admitted'] is True
        and uuid.UUID(hex=admission['attempt_id']).hex == admission['attempt_id'], 'Root attempt/review witness')
    return plan


def admission(path):
    namespace = dict(native.admission.__globals__, AP=AP, PREP=PREP, validate_plan=validate_plan)
    plan = FunctionType(native.admission.__code__, namespace, 'original_admission')(path)
    for path,digest in plan['local_API_sha256'].items():
        require(Path(path).is_absolute() and sha(path) == digest, 'Pinned local native API/header/library endpoint')
    return plan


def queue_sources(plan):
    namespace = dict(native.queue_sources.__globals__, AP=AP, PREP=PREP)
    return FunctionType(native.queue_sources.__code__, namespace, 'original_queue_sources')(plan)


def validate_result(row, rank, expected_UUID):
    require(row['passed'] is True and row['physical_gpu'] == rank and row['actual_UUID'] == expected_UUID
        and row['SM'] == ([12,0] if rank in (0,1,5) else [8,9]), 'Actual pinned GPU UUID and SM clock witness')
    require(row['timestamp_mapping_qualified_for_observed_probe'] is True
        and row['full600_clock_mapping_qualified'] is False and row['failure'] is None
        and row['failure_code'] == 0 and row['CUPTI_API_version'] >= 130000
        and row['timestamp_callback_calls'] > 0 and row['overflow'] == row['unexpected_activity_kinds']
        == row['dropped_global'] == row['dropped_context'] == 0
        and row['activity_count'] == 32 and 32 <= row['callback_count'] <= 64,
        'Clock provider, complete event-only capture and unique bounded callback records')
    require(row['CUDA_event_pairs'] == 16 and row['kernel_trace'] is False and row['HES'] is False
        and row['added_CUDA_fences'] == 0 and row['pool_host_bytes'] == row['configured_device_pool_bytes'] == 4*65536
        and row['elapsed_absolute_tolerance_ns'] == 2000 and row['elapsed_relative_tolerance_ppm'] == 50
        and 0 < row['host_seconds'] < 35, 'Declared probe-only bounds and tolerance')
    samples, events, pairs = row['clock_samples'], row['events'], row['pairs']
    require(len(samples) == 3 and all(isinstance(v,int) and v > 0 for s in samples for v in s.values())
        and all(s['before_ns'] <= s['cupti_ns'] <= s['after_ns'] for s in samples),
        'cuptiGetTimestamp inside actual CLOCK_MONOTONIC call brackets')
    require(len(events) == 32 and len(pairs) == 16
        and [e['ordinal'] for e in events] == list(range(1,33)), 'Exact32 event identities and16 declared pairs')
    for key in ('opaque_handle','eventId','cudaEventSyncId','deviceTimestamp'):
        require(len(set(e[key] for e in events)) == 32, 'Unique event generation/timestamp: '+key)
    for key in ('contextId','streamId','deviceId'):
        require(len(set(e[key] for e in events)) == 1, 'One actual probe context/stream/device: '+key)
    for i,event in enumerate(events):
        require(all(isinstance(v,int) and v >= 0 for v in event.values()) and event['unique_matches'] == 1
            and event['callback_aliases'] in (1,2)
            and 0 < event['enqueue_before_ns'] <= event['enqueue_after_ns'] <= event['query_complete_after_ns']
            and event['enqueue_before_ns'] <= event['deviceTimestamp'] <= event['query_complete_after_ns']
            and (i == 0 or events[i-1]['deviceTimestamp'] < event['deviceTimestamp']),
            'Actual Event2 timestamp within enqueue/query-complete host bounds; no reversal')
    for i,pair in enumerate(pairs):
        require(pair['first_ordinal'] == 2*i+1 and pair['last_ordinal'] == 2*i+2
            and pair['host_sleep_requested_ms'] == OPERATION['host_sleep_ms'][i], 'Exact delayed event pair')
        elapsed = pair['CUDA_elapsed_ms']
        delta = events[2*i+1]['deviceTimestamp'] - events[2*i]['deviceTimestamp']
        require(isinstance(elapsed,(int,float)) and math.isfinite(elapsed) and elapsed > 0
            and abs(delta-elapsed*1e6) <= 2000+delta*50/1e6, 'Declared CUDA elapsed agreement; no fitted affine map')
    return row


def library_gate(maps, libraries):
    require(len(maps)<=2**20,'Bounded actual native library mapping metadata')
    expected=set(libraries)
    found=set()
    for line in maps.splitlines():
        fields=line.split(None,5)
        if len(fields)==6 and Path(fields[5]).name.startswith(('libcupti.so','libcudart.so')):
            require(not fields[5].endswith(' (deleted)'),'Live pinned library mapping')
            found.add(str(Path(fields[5]).resolve()))
    require(found==expected,'Only exact preloaded source-reviewed CUPTI/CUDART libraries')
    return sorted(found)


def run(plan, rank, output):
    require(rank in range(6) and os.environ.get('CUDA_VISIBLE_DEVICES') == plan['GPU_UUIDs'][rank],
        'One canonical leased UUID per event-only process')
    signal.alarm(plan['cost']['worker_seconds'])
    sys.path[:0] = [str(HERE),str(HERE.parent)]
    import pm_sft_pcie_controller_v1 as base
    descriptors = base.inherited_leases(base.LAB, plan['GPU_UUIDs'])
    require(len(descriptors) == 7, 'Original inherited labSH/all6UUID EX FDs, without acquisition')
    outer = output.parent
    root_launch, job = read(outer/'launch.json'), read(outer/'job.json')
    launch_path=output/f'rank{rank}.launch.json'
    deadline=time.monotonic()+2
    while not launch_path.exists():
        require(time.monotonic()<deadline,'Bounded controller child-launch publication')
        time.sleep(.005)
    launch = read(launch_path)
    argv = [x.decode() for x in Path('/proc/self/cmdline').read_bytes().split(b'\0')[:-1]]
    require(root_launch['pid'] == launch['controller_pid'] == os.getppid()
        and launch['pid'] == os.getpid() and launch['command'] == argv
        and launch['plan_sha256'] == sha(AP) and root_launch['job_sha256'] == sha(outer/'job.json')
        and root_launch['source_sha256'] == job['source_sha256'] == queue_sources(plan)
        and root_launch['uuids'] == plan['GPU_UUIDs'] and root_launch['gpus'] == job['gpus'] == list(range(6))
        and job['label'] == plan['job_label']
        and root_launch['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'Actual inherited queued controller/direct child source and identity join')
    # Load exact pre-reviewed library identities before the helper; no API on import/help.
    libraries = []
    for path in plan['native_libraries']:
        libraries.append(ctypes.CDLL(path, mode=os.RTLD_GLOBAL|os.RTLD_NOW))
    library = ctypes.CDLL(str(HELPER), mode=os.RTLD_LOCAL|os.RTLD_NOW)
    with Path('/proc/self/maps').open() as stream:
        mapped=library_gate(stream.read(2**20+1),plan['native_libraries'])
    function = library.baseline32k_event_probe
    function.argtypes = [ctypes.c_char_p,ctypes.c_int,ctypes.c_int]; function.restype = ctypes.c_int
    result_path = output/f'rank{rank}.events.json'
    with result_path.open('xb') as stream:
        code = function(plan['GPU_UUIDs'][rank].encode(),rank,stream.fileno())
    row = read(result_path)
    write(output/f'rank{rank}.result.json',dict(rank=rank,PID=os.getpid(),native_exit_code=code,
        events=dict(path=str(result_path),sha256=sha(result_path)),inherited_lease_descriptors=descriptors,
        actual_native_library_paths=mapped,
        source_only_qualified=False, full600_qualified=False, observer_overhead_qualified=False))
    require(code == 0, 'Event-only native clock probe unknown/rejected: '+str(row.get('failure')))
    validate_result(row,rank,plan['GPU_UUIDs'][rank])
    signal.alarm(0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--rank',type=int)
    args=parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"native_library_loads":0,"framework_imports":0}');return
    require(args.output is not None and args.rank is not None,'Explicit actual root-owned clock probe output/rank')
    run(admission(args.plan),args.rank,args.output.resolve())


if __name__ == '__main__':main()
