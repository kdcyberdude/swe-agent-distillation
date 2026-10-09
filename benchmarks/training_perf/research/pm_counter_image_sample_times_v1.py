"""CPU image-only NVPW timestamp query. No CUDA/CUPTI target/NVML API.

ABI mirrors the installed nvperf_target.h metadata structures. This deprecated
host image API is diagnostic only, not a replacement sampler or byte evaluator.
Stored timestamps are not assumed to be CUPTI-object-converted CPU timestamps.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import time

LIBRARY = Path('/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/target/linux-desktop-glibc_2_11_3-x64/libnvperf_host.so')
LIBRARY_SHA = '2763effe9cfa89be5b3878c1c402150d3600e6b9686a8c438e48e49587719753'
HEADER = Path('/usr/local/cuda-13.2/targets/x86_64-linux/include/nvperf_target.h')


class Ranges(ctypes.Structure):
    _fields_ = [('structSize', ctypes.c_size_t), ('pPriv', ctypes.c_void_p),
                ('pCounterDataImage', ctypes.c_void_p), ('numRanges', ctypes.c_size_t)]


class SampleTime(ctypes.Structure):
    _fields_ = [('structSize', ctypes.c_size_t), ('pPriv', ctypes.c_void_p),
                ('pCounterDataImage', ctypes.c_void_p), ('rangeIndex', ctypes.c_size_t),
                ('timestampStart', ctypes.c_uint64), ('timestampEnd', ctypes.c_uint64)]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''): digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {28, 29}); began = time.monotonic()
    assert sha(LIBRARY) == LIBRARY_SHA
    assert ctypes.sizeof(Ranges) == 32 and ctypes.sizeof(SampleTime) == 48
    data = bytearray(args.image.read_bytes()); before = hashlib.sha256(data).hexdigest()
    assert len(data) <= 256 * 1024**2
    image = (ctypes.c_uint8 * len(data)).from_buffer(data)
    library = ctypes.CDLL(str(LIBRARY), mode=ctypes.RTLD_LOCAL)
    count_function = library.NVPW_CounterData_GetNumRanges
    count_function.argtypes, count_function.restype = [ctypes.POINTER(Ranges)], ctypes.c_int
    sample_function = library.NVPW_PeriodicSampler_CounterData_GetSampleTime
    sample_function.argtypes, sample_function.restype = [ctypes.POINTER(SampleTime)], ctypes.c_int
    count = Ranges(ctypes.sizeof(Ranges), None, ctypes.addressof(image), 0)
    result = count_function(ctypes.byref(count))
    emitted, info = {}, None
    for line in args.capture.read_text().splitlines():
        row = json.loads(line)
        if row.get('type') == 'sample': emitted[row['index']] = row
        if row.get('type') == 'counter_info': info = row
    assert info is not None
    rejected = max(emitted) + 1
    indices = sorted({0, 1, rejected - 2, rejected - 1, rejected, rejected + 1,
                      rejected + 2, info['completed_samples'] - 1})
    rows = []
    if result == 0:
        for index in indices:
            assert 0 <= index < count.numRanges
            sample = SampleTime(ctypes.sizeof(SampleTime), None, ctypes.addressof(image), index, 0, 0)
            status = sample_function(ctypes.byref(sample))
            row = {'index': index, 'return_code': status,
                   'stored_start': sample.timestampStart, 'stored_end': sample.timestampEnd,
                   'stored_duration': int(sample.timestampEnd) - int(sample.timestampStart),
                   'uint64_max_start': sample.timestampStart == 2**64 - 1,
                   'uint64_max_end': sample.timestampEnd == 2**64 - 1}
            if index in emitted:
                old = emitted[index]
                row['retained_CUPTI_cpu_start'] = old['start_cpu_ns']
                row['retained_CUPTI_cpu_end'] = old['end_cpu_ns']
                row['matches_emitted_CUPTI_timestamps'] = [sample.timestampStart, sample.timestampEnd] == [old['start_cpu_ns'], old['end_cpu_ns']]
            rows.append(row)
    report = {'scope': 'Read-only stored-image diagnostic; no GPU target, CUDA context, device enumeration, hardware collection or byte aggregation',
              'status': 'image host API returned success' if result == 0 else 'image host API unavailable/failed',
              'num_ranges_return_code': result, 'num_ranges': count.numRanges,
              'retained_counter_info': info, 'first_unemitted_index': rejected,
              'sample_times': rows, 'ABI_sizes': {'Ranges': ctypes.sizeof(Ranges), 'SampleTime': ctypes.sizeof(SampleTime)},
              'called_symbols': ['NVPW_CounterData_GetNumRanges', 'NVPW_PeriodicSampler_CounterData_GetSampleTime'],
              'cuda_CUPTI_target_NVML_functions_called': [], 'no_host_initialize_called': True,
              'timestamp_domain': 'Stored NVPW values; equality with recorded CUPTI converted timestamps checked only where emitted',
              'source_sha256': {str(Path(__file__).resolve()): sha(__file__), str(LIBRARY): LIBRARY_SHA,
                                str(HEADER): sha(HEADER), str(args.capture.resolve()): sha(args.capture),
                                str(args.image.resolve()): before},
              'image_unchanged': hashlib.sha256(data).hexdigest() == before,
              'wall_seconds': time.monotonic() - began,
              'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'whole_update_dram_gb_s': None, 'six_gpu_training_dram_gb_s': None}
    assert report['image_unchanged'] and report['wall_seconds'] <= 60 and report['peak_rss_bytes'] <= 1024**3
    with args.output.open('x') as stream: json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps({'status': report['status'], 'num_ranges': count.numRanges, 'sample_times': rows}))


if __name__ == '__main__': main()
