"""Read actual launch geometry from the independently closed five-second CUDA trace."""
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
CONTROL = BASE/'native_P16384_nsys5_fd_v546'
OUTPUT = BASE/'current_trace_geometry_v502_cache'
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from inference_adk_qat_profile_readout import group


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    signal.alarm(60)
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    inputs = json.loads((CONTROL/'closed_profile_inputs_v502_cache.json').read_text())
    closed = json.loads((CONTROL/'closed_diagnostic_v546.json').read_text())
    preview = json.loads((CONTROL/'trace_preview_v502_cache.json').read_text())
    assert closed['original_whole_window_work_valid'] and closed['same_capture_step_work']['valid']
    database = Path(inputs['database'])
    assert sha(database) == inputs['database_sha256'] == preview['GPU_profile']['sha256']
    counts, durations = defaultdict(Counter), defaultdict(Counter)
    geometries = defaultdict(Counter)
    geometry_counts = defaultdict(Counter)
    categories = defaultdict(Counter)
    small_grids = defaultdict(Counter)
    local_memory = defaultdict(Counter)
    recorded_graphs = defaultdict(Counter)
    with sqlite3.connect(f'file:{database.resolve()}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        names = dict(db.execute('select id,value from StringIds'))
        details = [dict(row) for row in db.execute('select * from ANALYSIS_DETAILS')]
        clocks = [dict(row) for row in db.execute('select * from TARGET_INFO_SESSION_START_TIME')]
        assert len(details) == len(clocks) == 1
        lower = details[0]['startTime']-clocks[0]['systemClockNs']
        upper = details[0]['stopTime']-clocks[0]['systemClockNs']
        assert [lower,upper] == preview['GPU_profile']['capture_interval_ns']
        devices = {row['id']:dict(row) for row in db.execute('select * from TARGET_INFO_GPU')}
        for row in db.execute('select * from TARGET_INFO_CUDA_DEVICE'):
            assert row['uuid'] == devices[row['gpuId']]['uuid']
            assert row['numMultiprocessors'] == devices[row['gpuId']]['smCount']
        query = 'select * from CUPTI_ACTIVITY_KIND_KERNEL where end>? and start<?'
        for row in db.execute(query, (lower,upper)):
            start, end = max(lower,row['start']), min(upper,row['end'])
            assert end >= start
            if end == start:
                continue
            device, name = row['deviceId'], names[row['demangledName']]
            duration = end-start
            category = group(name)
            grid = tuple(row[key] for key in ('gridX','gridY','gridZ'))
            block = tuple(row[key] for key in ('blockX','blockY','blockZ'))
            assert all(isinstance(value,int) and value>0 for value in (*grid,*block))
            blocks = grid[0]*grid[1]*grid[2]
            geometry = (name,grid,block,row['registersPerThread'],row['staticSharedMemory'],
                        row['dynamicSharedMemory'],row['localMemoryPerThread'],row['localMemoryTotal'])
            counts[device][name] += 1
            durations[device][name] += duration
            categories[device][category] += duration
            geometries[(device,category)][geometry] += duration
            geometry_counts[(device,category)][geometry] += 1
            if blocks < devices[device]['smCount']:
                small_grids[device][category] += duration
            if row['localMemoryPerThread'] or row['localMemoryTotal']:
                local_memory[device][category] += duration
            if row['graphId']:
                recorded_graphs[device][category] += duration
    result = []
    for prior in preview['kernel_inventory']:
        device = prior['device']
        assert devices[device]['uuid'] == prior['uuid']
        total = sum(durations[device].values())
        assert abs(total/1e6-prior['summed_named_kernel_ms']) < 1e-6
        for item in prior['top_named_kernels']:
            assert counts[device][item['name']] == item['calls']
            assert abs(durations[device][item['name']]/1e6-item['total_ms']) < 1e-6
        rows = []
        for category, duration in sorted(categories[device].items()):
            top = []
            for geometry, elapsed in geometries[(device,category)].most_common(12):
                name,grid,block,registers,static,dynamic,local,total_local = geometry
                top.append(dict(name=name,grid=list(grid),block=list(block),
                    registers_per_thread=registers,static_shared_bytes=static,dynamic_shared_bytes=dynamic,
                    local_bytes_per_thread=local,local_bytes_total=total_local,
                    calls=geometry_counts[(device,category)][geometry],summed_ms=elapsed/1e6,
                    fraction_of_category_named_time=elapsed/duration))
            rows.append(dict(category=category,summed_ms=duration/1e6,
                fraction_of_all_named_time=duration/total,
                fraction_of_category_time_grid_blocks_below_SM_count=small_grids[device][category]/duration,
                fraction_of_category_time_with_recorded_local_memory=local_memory[device][category]/duration,
                fraction_of_category_time_with_nonzero_graph_ID=recorded_graphs[device][category]/duration,
                distinct_launch_geometries=len(geometries[(device,category)]),top_geometries=top))
        result.append(dict(device=device,uuid=prior['uuid'],name=devices[device]['name'],
            SM_count=devices[device]['smCount'],summed_named_ms=total/1e6,categories=rows))
    assert sha(database) == inputs['database_sha256']
    report = dict(passed=True,database=str(database),database_sha256=inputs['database_sha256'],
        capture_interval_ns=[lower,upper],capture_clock_origin=clocks,per_gpu=result,
        conservation_against_independently_closed_preview=True,
        source_sha256={str(path):sha(path) for path in (Path(__file__),
            CONTROL/'closed_profile_inputs_v502_cache.json',CONTROL/'closed_diagnostic_v546.json',
            CONTROL/'trace_preview_v502_cache.json',ROOT/'benchmarks/training_perf/inference_adk_qat_profile_readout.py')},
        scope='Actual clipped named-kernel launch geometry in one previously closed five-second trace. '
              'Category/name grouping is unchanged and sums/top kernel counts reconcile exactly. '
              'Grid blocks below SM count are descriptive; large grids do not prove occupancy, '
              'and recorded local memory does not prove measured spill traffic. Nonzero graph IDs '
              'do not label graph interiors. No request shape, prefill/decode phase, causal hardware '
              'comparison, recoverable-time estimate, speedup, new MFU, numerical or quality proof.')
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/'launch_geometry.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps([dict(device=row['device'],SMs=row['SM_count'],
        categories=[{key:item[key] for key in ('category','fraction_of_all_named_time',
            'fraction_of_category_time_grid_blocks_below_SM_count',
            'fraction_of_category_time_with_recorded_local_memory')} for item in row['categories']])
        for row in result],indent=2))
