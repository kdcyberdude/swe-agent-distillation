"""CPU-only raw five-counter integrity and certainly-contained copy-phase readout."""
import argparse
import json
import math
from pathlib import Path
import statistics

import pm_byte_readout_v1 as pm
import sft_pm_prefix_readout_v5 as strict

METRICS = ['dram__bytes_read.sum', 'dram__bytes_write.sum', 'dram__bytes.sum', 'pcie__read_bytes.sum', 'pcie__write_bytes.sum']


def projected_dram(records):
    # The unchanged V5 integrity helper validates first3 DRAM columns and all times.
    # All five original raw columns are independently checked below; none are rewritten on disk.
    return [{**row, 'metric_values_bytes': row['metric_values_bytes'][:3]} if 'metric_values_bytes' in row else row for row in records]


def validate_raw_five(records):
    samples = [row for row in records if row['type'] == 'sample']
    groups = [[row for row in records if row['type'] == name] for name in ('sample_observation', 'final_sample_before_validation', 'sample')]
    pm.require(all(len(group) == len(samples) for group in groups), 'Incomplete raw five-column ledger')
    for index, rows in enumerate(zip(*groups)):
        values = rows[0]['metric_values_bytes']
        pm.require(all(row['index'] == index and row['metric_values_bytes'] == values for row in rows), 'Raw five metrics changed online/final/sample')
        pm.require(len(values) == 5 and (index == 0 or all(math.isfinite(v) and v >= 0 for v in values)), 'Invalid post-guard raw bytes')
    return samples


def analyze(job):
    job = Path(job).resolve()
    recipe, parent, receipt = [json.loads((job / name).read_text()) for name in ('job.json', 'receipt.json', 'worker/pilot-receipt.json')]
    pm.require(parent['exit_code'] == receipt['collector_exit_code'] == receipt['workload_exit_code'] == 0 and not parent['timed_out'], 'Pilot did not complete')
    pm.require(recipe['gpus'] == [2] and receipt['physical_gpu'] == 2 and receipt['status'] == 'PCIe_DRAM_copy_calibration_capture_complete', 'Calibration scope mismatch')
    for path, digest in recipe['source_sha256'].items():
        pm.require(pm.sha(job / 'sources' / digest) == digest, 'Archived source changed: ' + path)
    for path, digest in receipt['output_sha256'].items():
        pm.require(pm.sha(path) == digest, 'Retained output changed: ' + path)
    records = pm.jsonl(job / 'worker/capture.jsonl')
    samples = validate_raw_five(records)
    _, summary, config = strict.capture_integrity(projected_dram(records))
    pm.require(summary == receipt['counter_summary'], 'Raw/controller DRAM summary differs')
    pm.require(config['chip'] == 'ad102' and [row['name'] for row in records if row['type'] == 'metric'] == METRICS, 'Unexpected metric order')
    pm.require(all(row['unit'] == 'byte' and row['scope'] == 'device' for row in records if row['type'] == 'metric'), 'Counter unit/scope changed')
    pm.require(pm.sha(job / 'worker/counter-image-before-final.bin') == pm.sha(job / 'worker/counter-image.bin'), 'Stopped image changed')
    alignment = strict.clock_alignment(records)
    workload = pm.jsonl(job / 'worker/workload.jsonl')
    done = next(row for row in workload if row['type'] == 'workload_done')
    pm.require(done == receipt['workload_done'] and done['host_roundtrip_bytes_exact'] and done['peak_NVML_total_bytes'] <= 3 * 2**30, 'Payload/resource proof missing')
    phases = [row for row in workload if row['type'] == 'copy_phase']
    pm.require(phases == [{**row, 'type': 'copy_phase'} for row in done['phases']] and len(phases) == 6, 'Copy phase ledger changed')
    ready = next(row for row in records if row['type'] == 'ready')
    pm.require(ready == receipt['collector_ready'] and ready['first_sample_discard'] and ready['monotonic_ns'] <= phases[0]['start_monotonic_ns'], 'Guard not ready before copies')
    low, high = alignment['offset_min_cpu_minus_monotonic_ns'], alignment['offset_max_cpu_minus_monotonic_ns']
    results = []
    for phase in phases + [row for row in workload if row['type'] == 'idle_phase']:
        start, end = phase['start_monotonic_ns'], phase['end_monotonic_ns']
        selected = [row for row in samples[1:] if row['start_cpu_ns'] - high >= start and row['end_cpu_ns'] - low <= end]
        pm.require(selected, 'No certainly-contained samples in phase')
        covered = sum(row['end_cpu_ns'] - row['start_cpu_ns'] for row in selected)
        counts = [math.fsum(row['metric_values_bytes'][i] for row in selected) for i in range(5)]
        pm.require(all(b['start_cpu_ns'] == a['end_cpu_ns'] for a, b in zip(selected, selected[1:])), 'Gap within selected calibration phase')
        rate = [row for row in workload if row['type'] == 'nvml_pcie_rate' and row['monotonic_before_ns'] >= start and row['monotonic_after_ns'] <= end]
        payload = phase.get('known_completed_payload_bytes')
        if payload is not None:
            pm.require(payload == phase['payload_bytes_per_copy'] * phase['completed_copies'] and phase['completed_copies'] > 0, 'Payload is not completed copy count')
        results.append({'phase': phase, 'complete_PM_sample_count': len(selected), 'covered_ns': covered, 'phase_coverage_pct': 100 * covered / (end - start), 'uncovered_phase_ns': end - start - covered, 'metric_counts_bytes': dict(zip(METRICS, counts)), 'pcie_read_GB_s': counts[3] / covered, 'pcie_write_GB_s': counts[4] / covered, 'pcie_read_write_sum_GB_s': (counts[3] + counts[4]) / covered, 'dram_read_write_GB_s': counts[2] / covered, 'pcie_read_vs_FULL_phase_payload_ratio': counts[3] / payload if payload else None, 'pcie_write_vs_FULL_phase_payload_ratio': counts[4] / payload if payload else None, 'counter_granularity_residues_mod512': {METRICS[i]: sorted({value['metric_values_bytes'][i] % 512 for value in selected}) for i in (3, 4)}, 'NVML_observations': {'samples_with_query_brackets_inside_phase': len(rate), 'median_RX_KB_s': statistics.median(row['rx_KB_s'] for row in rate) if rate else None, 'median_TX_KB_s': statistics.median(row['tx_KB_s'] for row in rate) if rate else None, 'negotiated_generation_width_observations': sorted({(row['negotiated_generation'], row['negotiated_width']) for row in rate}), 'integrated_bytes': None, 'limitation': 'Query brackets do not reveal the driver20ms counter-window endpoints; no exact phase bytes/rate integration inferred.'}})
    evidence = {str(path): pm.sha(path) for path in (job / 'job.json', job / 'receipt.json', job / 'launch.json', Path(__file__), Path(strict.__file__), Path(pm.__file__))}
    evidence.update({str(path): pm.sha(path) for path in (job / 'worker').iterdir() if path.is_file()})
    return {'schema': 'pcie_DRAM_copy_calibration_v1', 'status': 'valid_bounded_device_counter_capture', 'physical_gpu': 2, 'scope': 'Device-wide512Bgranularity counter calibration, including observed GUI/NVML/driver activity. Phase rates divide actual accepted counters by contained complete-sample time; no idle subtraction, payload replacement, interpolation or wire/protocol claim.', 'capture_integrity': {'single_pass': 1, 'raw_samples_including_discarded_guard0': len(samples), 'whole_guard0_discarded': True, 'all_five_counter_values_exact_online_final': True, 'Stopped_image_unchanged': True}, 'clock_alignment': alignment, 'phases': results, 'whole_training_pcie_gb_s': None, 'whole_update_dram_gb_s': None, 'six_gpu_training_dram_gb_s': None, 'NVML_integrated_bytes': None, 'PCIe_wire_bytes': None, 'scope_limits': ['Known full-phase payload and contained-PM counts have different endpoint coverage. Ratios are calibration observations, not equality gates.', 'No replay or attribution to individual cables/endpoints/NCCL is proven by this one GPU2 host-copy pilot.', 'Read/write direction must be inferred and reported from H2D/D2H observations before assigning RX/TX names.', 'NVML provides20ms driver rate windows. PCIe metric metadata states512Bgranularity; physical protocol overhead semantics remain unverified.', 'Graph training PCIe axis remainsnull until actual declared training ROI capture.'], 'evidence_sha256': evidence}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.job)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps({'status': report['status'], 'phases': len(report['phases']), 'whole_training_pcie_gb_s': None}))
