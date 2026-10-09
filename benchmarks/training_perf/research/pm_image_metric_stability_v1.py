"""CPU-only CUPTI HostEvaluate of retained image; no PM object/target/device API."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import time

LIBRARY = Path('/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64/libcupti.so.13.4')
NVPERF = Path('/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/target/linux-desktop-glibc_2_11_3-x64/libnvperf_host.so')


class Initialize(ctypes.Structure):
    _fields_ = [('structSize', ctypes.c_size_t), ('pPriv', ctypes.c_void_p),
                ('profilerType', ctypes.c_int), ('pChipName', ctypes.c_char_p),
                ('pCounterAvailabilityImage', ctypes.c_void_p), ('pHostObject', ctypes.c_void_p),
                ('pSinglePassMetricSetName', ctypes.c_char_p)]


class Evaluate(ctypes.Structure):
    _fields_ = [('structSize', ctypes.c_size_t), ('pPriv', ctypes.c_void_p),
                ('pHostObject', ctypes.c_void_p), ('pCounterDataImage', ctypes.c_void_p),
                ('counterDataImageSize', ctypes.c_size_t), ('rangeIndex', ctypes.c_size_t),
                ('ppMetricNames', ctypes.POINTER(ctypes.c_char_p)), ('numMetrics', ctypes.c_size_t),
                ('pMetricValues', ctypes.POINTER(ctypes.c_double))]


class Deinitialize(ctypes.Structure):
    _fields_ = [('structSize', ctypes.c_size_t), ('pPriv', ctypes.c_void_p), ('pHostObject', ctypes.c_void_p)]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--values', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {28, 29})
    began = time.monotonic()
    assert sha(LIBRARY) == '91ca413abbbc5808940f175f60d7736fc4a7f56a300a5c4dccb36998fab69e3a'
    assert sha(NVPERF) == '2763effe9cfa89be5b3878c1c402150d3600e6b9686a8c438e48e49587719753'
    records = [json.loads(line) for line in (args.job / 'worker/capture.jsonl').read_text().splitlines()]
    observations = [r for r in records if r['type'] == 'sample_observation']
    assert [r['index'] for r in observations] == list(range(len(observations)))
    image_path, availability_path = args.job / 'worker/counter-image.bin', args.job / 'worker/availability.bin'
    image, availability = bytearray(image_path.read_bytes()), bytearray(availability_path.read_bytes())
    image_before = hashlib.sha256(image).hexdigest()
    image_buffer = (ctypes.c_uint8 * len(image)).from_buffer(image)
    availability_buffer = (ctypes.c_uint8 * len(availability)).from_buffer(availability)
    ctypes.CDLL(str(NVPERF), mode=ctypes.RTLD_GLOBAL)
    library = ctypes.CDLL(str(LIBRARY), mode=ctypes.RTLD_LOCAL)
    initialize, evaluate, deinitialize = library.cuptiProfilerHostInitialize, library.cuptiProfilerHostEvaluateToGpuValues, library.cuptiProfilerHostDeinitialize
    for function, abi in ((initialize, Initialize), (evaluate, Evaluate), (deinitialize, Deinitialize)):
        function.argtypes, function.restype = [ctypes.POINTER(abi)], ctypes.c_int
    assert (ctypes.sizeof(Initialize), ctypes.sizeof(Evaluate), ctypes.sizeof(Deinitialize)) == (56, 72, 24)
    init = Initialize(ctypes.sizeof(Initialize), None, 1, b'AD102', ctypes.addressof(availability_buffer), None, None)
    assert initialize(ctypes.byref(init)) == 0 and init.pHostObject
    names = (ctypes.c_char_p * 3)(b'dram__bytes_read.sum', b'dram__bytes_write.sum', b'dram__bytes.sum')
    mismatches = []
    try:
        with args.values.open('x') as stream:
            for old in observations:
                values = (ctypes.c_double * 3)()
                params = Evaluate(ctypes.sizeof(Evaluate), None, init.pHostObject, ctypes.addressof(image_buffer), len(image), old['index'], names, 3, values)
                status = evaluate(ctypes.byref(params))
                assert status == 0
                row = {'index': old['index'], 'return_code': status, 'metric_values_bytes': list(values)}
                if row['metric_values_bytes'] != old['metric_values_bytes']:
                    mismatches.append({'index': old['index'], 'online': old['metric_values_bytes'], 'offline_host': row['metric_values_bytes']})
                stream.write(json.dumps(row) + '\n')
    finally:
        closing = Deinitialize(ctypes.sizeof(Deinitialize), None, init.pHostObject)
        assert deinitialize(ctypes.byref(closing)) == 0
    report = {'status': 'PASS exact completed metric stability' if not mismatches else 'completed metrics differ',
              'evaluated_ranges': len(observations), 'mismatches': mismatches,
              'called_symbols': ['cuptiProfilerHostInitialize', 'cuptiProfilerHostEvaluateToGpuValues', 'cuptiProfilerHostDeinitialize'],
              'target_CUDA_NVML_calls': [], 'image_unchanged': hashlib.sha256(image).hexdigest() == image_before,
              'scope': 'Retained-image host evaluation only; original capture remains rejected; no timestamp recovery, byte aggregation or rate promotion.',
              'whole_update_dram_gb_s': None, 'six_gpu_training_dram_gb_s': None,
              'evidence_sha256': {str(p.resolve()): sha(p) for p in [Path(__file__), LIBRARY, NVPERF, image_path, availability_path, args.job / 'worker/capture.jsonl', args.values, Path('/usr/local/cuda-13.2/targets/x86_64-linux/include/cupti_profiler_host.h')]},
              'wall_seconds': time.monotonic() - began, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    assert report['image_unchanged'] and report['wall_seconds'] < 120 and report['peak_rss_bytes'] < 2 * 1024**3
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: report[k] for k in ('status', 'evaluated_ranges', 'mismatches', 'image_unchanged', 'wall_seconds', 'peak_rss_bytes')}))


if __name__ == '__main__':
    main()
