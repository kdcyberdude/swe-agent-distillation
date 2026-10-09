"""Read-only scan of stored PM timestamps; no CUDA or CUPTI target calls."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import pm_counter_image_sample_times_v1 as abi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {28, 29})
    began = time.monotonic()
    assert abi.sha(abi.LIBRARY) == abi.LIBRARY_SHA
    data = bytearray(args.image.read_bytes())
    assert len(data) <= 256 * 1024**2
    digest = hashlib.sha256(data).hexdigest()
    image = (ctypes.c_uint8 * len(data)).from_buffer(data)
    library = ctypes.CDLL(str(abi.LIBRARY), mode=ctypes.RTLD_LOCAL)
    ranges = library.NVPW_CounterData_GetNumRanges
    ranges.argtypes, ranges.restype = [ctypes.POINTER(abi.Ranges)], ctypes.c_int
    sample_time = library.NVPW_PeriodicSampler_CounterData_GetSampleTime
    sample_time.argtypes, sample_time.restype = [ctypes.POINTER(abi.SampleTime)], ctypes.c_int
    count = abi.Ranges(ctypes.sizeof(abi.Ranges), None, ctypes.addressof(image), 0)
    assert ranges(ctypes.byref(count)) == 0 and count.numRanges <= 25000
    emitted, batches, anchors, batch = {}, [], [], None
    for line in args.capture.read_text().splitlines():
        record = json.loads(line)
        if record['type'] == 'counter_info':
            batch = {'batch': len(batches), **record, 'emitted_indices': []}
            batches.append(batch)
        elif record['type'] == 'sample':
            assert batch is not None and record['index'] not in emitted
            record['batch'] = batch['batch']
            emitted[record['index']] = record
            batch['emitted_indices'].append(record['index'])
        elif record['type'] == 'clock_anchor':
            anchors.append(record)
    assert sorted(emitted) == list(range(len(emitted)))
    rows, raw_failures, converted_failures = [], [], []
    for index in range(count.numRanges):
        value = abi.SampleTime(ctypes.sizeof(abi.SampleTime), None, ctypes.addressof(image), index, 0, 0)
        status = sample_time(ctypes.byref(value))
        assert status == 0
        start, end = int(value.timestampStart), int(value.timestampEnd)
        row = {'index': index, 'stored_start': start, 'stored_end': end,
               'stored_duration_ns': end - start, 'api_return_code': status}
        if index:
            row['stored_gap_from_previous_end_ns'] = start - rows[-1]['stored_end']
            if end <= start or start < rows[-1]['stored_end'] or 2**64 - 1 in (start, end):
                raw_failures.append(index)
        old = emitted.get(index)
        if old:
            cpu_start, cpu_end = old['start_cpu_ns'], old['end_cpu_ns']
            row.update({'emission_batch': old['batch'], 'converted_start': cpu_start,
                        'converted_end': cpu_end, 'converted_duration_ns': cpu_end - cpu_start,
                        'stored_minus_converted_start_ns': start - cpu_start,
                        'stored_minus_converted_end_ns': end - cpu_end})
            if index:
                row['converted_gap_from_previous_emitted_end_ns'] = cpu_start - emitted[index - 1]['end_cpu_ns']
                if cpu_end <= cpu_start or cpu_start < emitted[index - 1]['end_cpu_ns']:
                    converted_failures.append(index)
        rows.append(row)
    for item in batches:
        indices = item.pop('emitted_indices')
        item['emitted_count'] = len(indices)
        if indices:
            first, last = rows[indices[0]], rows[indices[-1]]
            item.update({'first_emitted_index': first['index'], 'last_emitted_index': last['index'],
                         'first_converted_gap_ns': first.get('converted_gap_from_previous_emitted_end_ns'),
                         'first_stored_minus_converted_end_ns': first['stored_minus_converted_end_ns'],
                         'last_stored_minus_converted_end_ns': last['stored_minus_converted_end_ns']})
    first, last = rows[1], rows[len(emitted) - 1]
    raw_elapsed = last['stored_end'] - first['stored_end']
    converted_elapsed = last['converted_end'] - first['converted_end']
    report = {
        'scope': 'Image-only CPU diagnostic. Stored GPU-domain values and previously emitted CPU-converted values are separate; no counter bytes or bandwidth inferred.',
        'status': 'complete stored image scan', 'raw_ranges': count.numRanges,
        'emitted_cpu_timestamp_ranges': len(emitted), 'first_rejected_unemitted_index': len(emitted),
        'raw_post_guard_invalid_indices': raw_failures,
        'raw_post_guard_durations_ns': sorted({r['stored_duration_ns'] for r in rows[1:]}),
        'raw_post_guard_gaps_ns': sorted({r['stored_gap_from_previous_end_ns'] for r in rows[1:]}),
        'emitted_cpu_invalid_indices': converted_failures,
        'emitted_cpu_post_guard_durations_ns': sorted({r['converted_duration_ns'] for r in rows[1:len(emitted)]}),
        'emitted_cpu_post_guard_gaps_ns': sorted({r['converted_gap_from_previous_emitted_end_ns'] for r in rows[1:len(emitted)]}),
        'accepted_endpoint_conversion_drift': {'raw_elapsed_ns': raw_elapsed, 'converted_elapsed_ns': converted_elapsed,
                                               'converted_minus_raw_elapsed_ns': converted_elapsed - raw_elapsed,
                                               'relative_difference_ppm': (converted_elapsed - raw_elapsed) / raw_elapsed * 1e6},
        'batches': batches, 'retained_clock_anchors': anchors, 'sample_times': rows,
        'failed_converted_timestamp_values': None,
        'failed_exact_interval_clause': None,
        'image_unchanged': hashlib.sha256(data).hexdigest() == digest,
        'called_symbols': ['NVPW_CounterData_GetNumRanges', 'NVPW_PeriodicSampler_CounterData_GetSampleTime'],
        'CUDA_CUPTI_target_NVML_calls': [], 'no_initialize_called': True,
        'source_sha256': {str(Path(__file__).resolve()): abi.sha(__file__), str(Path(abi.__file__).resolve()): abi.sha(abi.__file__),
                          str(abi.LIBRARY): abi.LIBRARY_SHA, str(abi.HEADER): abi.sha(abi.HEADER),
                          str(args.image.resolve()): digest, str(args.capture.resolve()): abi.sha(args.capture)},
        'wall_seconds': time.monotonic() - began,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'whole_update_dram_gb_s': None, 'six_gpu_training_dram_gb_s': None,
    }
    assert report['image_unchanged'] and report['wall_seconds'] <= 60 and report['peak_rss_bytes'] <= 1024**3
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: report[k] for k in ('status', 'raw_ranges', 'emitted_cpu_timestamp_ranges',
        'raw_post_guard_invalid_indices', 'raw_post_guard_durations_ns', 'raw_post_guard_gaps_ns',
        'emitted_cpu_post_guard_durations_ns', 'emitted_cpu_post_guard_gaps_ns',
        'accepted_endpoint_conversion_drift', 'wall_seconds', 'peak_rss_bytes')}))


if __name__ == '__main__':
    main()
