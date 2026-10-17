"""Closed SFT data, useful-work, board-energy and actual PM byte curves."""
import csv
import json
import math
from pathlib import Path
import sys

from arithmetic import PEAK_TFLOPS
from readout import counter_bounds
from protocol import sha

RESEARCH = Path(__file__).resolve().parents[1] / 'research'


def work_bounds(updates, start, end):
    contained = [row for row in updates if row['start_monotonic'] >= start and row['end_monotonic'] <= end]
    intersecting = [row for row in updates if row['end_monotonic'] > start and row['start_monotonic'] < end]
    lower = sum(row['useful_matrix_flops_estimate'] for row in contained)
    upper = sum(row['useful_matrix_flops_estimate'] for row in intersecting)
    scale = 100/((end-start)*sum(PEAK_TFLOPS)*1e12)
    return dict(useful_flops_estimate_lower=lower, useful_flops_estimate_upper=upper,
        mfu_estimate_lower_pct=lower*scale, mfu_estimate_upper_pct=upper*scale,
        completed_updates=len(contained), boundary_updates=len(intersecting)-len(contained),
        input_tokens=sum(row['input_tokens'] for row in contained),
        target_tokens=sum(row['target_tokens'] for row in contained),
        examples=sum(row['examples'] for row in contained))


def byte_bounds(samples, low, high, start, end):
    a, b = int(start*1e9), int(end*1e9)
    contained = [row for row in samples if row['start_cpu_ns']-high >= a and row['end_cpu_ns']-low <= b]
    intersecting = [row for row in samples if row['end_cpu_ns']-low > a and row['start_cpu_ns']-high < b]
    complete = (bool(samples) and samples[0]['start_cpu_ns']-low <= a
        and samples[-1]['end_cpu_ns']-high >= b
        and all(y['start_cpu_ns'] == x['end_cpu_ns'] for x, y in zip(samples, samples[1:])))
    lower = [math.fsum(row['metric_values_bytes'][k] for row in contained) for k in (2, 3, 4)]
    upper = [math.fsum(row['metric_values_bytes'][k] for row in intersecting) for k in (2, 3, 4)] if complete else None
    return dict(full_window_coverage=complete, contained_samples=len(contained),
        covered_seconds=sum(row['end_cpu_ns']-row['start_cpu_ns'] for row in contained)/1e9,
        dram_pcie_read_write_GB_s_lower=[value/(b-a) for value in lower],
        dram_pcie_read_write_GB_s_upper=None if upper is None else [value/(b-a) for value in upper])


def pm_samples(directory, gpu, uuid):
    sys.path.insert(0, str(RESEARCH))
    import pm_pcie_calibration_readout_v1 as five
    import sft_pm_prefix_readout_v5 as strict
    path = directory / 'capture.jsonl'
    with path.open() as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    samples = five.validate_raw_five(records)
    strict.capture_integrity(five.projected_dram(records))
    alignment = strict.clock_alignment(records)
    target = next(row for row in records if row['type'] == 'target')
    if target['physical_index'] != gpu or target['uuid'].lower().removeprefix('gpu-') != uuid.lower().removeprefix('gpu-'):
        raise ValueError('PM device UUID differs from SFT hardware allocation')
    if target['period_ns'] != 20_000_000 or sha(directory/'counter-image-before-final.bin') != sha(directory/'counter-image.bin'):
        raise ValueError('PM interval or stopped image changed')
    expected = ['dram__bytes_op_read.sum', 'dram__bytes_op_write.sum'] if gpu in (0, 1, 5) else ['dram__bytes_read.sum', 'dram__bytes_write.sum']
    expected += ['dram__bytes.sum', 'pcie__read_bytes.sum', 'pcie__write_bytes.sum']
    actual = [row for row in records if row['type'] == 'metric']
    if [row['name'] for row in actual] != expected or any(row['unit'] != 'byte' or row['scope'] != 'device' for row in actual):
        raise ValueError('PM metric identity/unit/scope changed')
    return samples[1:], alignment, sha(path)


def curves(arm):
    windows, data, losses, pm_evidence = [], [], [], []
    cumulative = dict(examples=0, input_tokens=0, target_tokens=0)
    for stage in arm['stages']:
        worker = stage['result']; job = Path(stage['job'])
        inputs = {}
        for row in worker['training_inputs']:
            inputs.setdefault(row['step']+1, []).append(row)
        updates = []
        for update in worker['steps']:
            batch = inputs[update['step']]
            if len(batch) != 4:
                raise ValueError('Completed SFT update does not contain global batch4')
            row = {**update, **{key: sum(item[key] for item in batch) for key in
                ('examples', 'input_tokens', 'target_tokens', 'useful_matrix_flops_estimate')}}
            updates.append(row)
            for key in cumulative:
                cumulative[key] += row[key]
            data.append(dict(step=row['step'], training_seconds=row['training_seconds'], **cumulative))
        losses.extend(dict(step=row['step'], training_seconds=row['training_seconds'], cross_entropy=row['loss'])
                      for row in worker['logs'] if 'loss' in row)
        energy = {uuid: [] for uuid in worker['gpu_uuids']}
        normalized = {uuid.lower().removeprefix('gpu-'): uuid for uuid in energy}
        with (job/'worker/telemetry.csv').open() as stream:
            for row in csv.DictReader(stream):
                uuid = normalized.get(row['uuid'].lower().removeprefix('gpu-'))
                if uuid and row['energy_millijoules']:
                    energy[uuid].append((float(row['monotonic_seconds']), float(row['energy_millijoules'])))
        for interval in worker['training_intervals']:
            local_windows = []
            start = interval['start_monotonic']; stop = interval['end_monotonic']
            while start < stop:
                end = min(start+60, stop)
                if end-start < 1:
                    break  # Keep subsecond tails in the retained raw evidence.
                row = dict(start_monotonic=start, end_monotonic=end, seconds=end-start,
                    training_seconds=interval['prior_training_seconds']+(start+end)/2-interval['start_monotonic'],
                    devices=[], **work_bounds(updates, start, end))
                bounds = [counter_bounds(rows, start, end) for rows in energy.values()]
                row.update(board_power_watts_lower=sum(item['lower_joules'] for item in bounds)/(end-start),
                    board_power_watts_upper=sum(item['upper_joules'] for item in bounds)/(end-start))
                local_windows.append(row)
                start = end
            for gpu, uuid in enumerate(worker['gpu_uuids']):
                directory = job/'worker/pm'/('block'+str(interval['block']))/('gpu'+str(gpu))
                samples, alignment, digest = pm_samples(directory, gpu, uuid)
                pm_evidence.append(dict(stage=stage['job'], block=interval['block'], gpu=gpu, sha256=digest,
                    clock_uncertainty_ns=alignment['uncertainty_envelope_ns']))
                for row in local_windows:
                    row['devices'].append(dict(gpu=gpu, uuid=uuid, **byte_bounds(samples,
                        alignment['offset_min_cpu_minus_monotonic_ns'], alignment['offset_max_cpu_minus_monotonic_ns'],
                        row['start_monotonic'], row['end_monotonic'])))
            for row in local_windows:
                row['all_six_counter_windows_covered'] = all(device['full_window_coverage'] for device in row['devices'])
                row['dram_pcie_read_write_GB_s_lower'] = [sum(device['dram_pcie_read_write_GB_s_lower'][k] for device in row['devices']) for k in range(3)]
                row['dram_pcie_read_write_GB_s_upper'] = [sum(device['dram_pcie_read_write_GB_s_upper'][k] for device in row['devices']) for k in range(3)] if row['all_six_counter_windows_covered'] else None
            windows.extend(local_windows)
    return dict(windows=windows, data=data, training_loss=losses, pm_evidence=pm_evidence,
        arithmetic=arm['stages'][0]['result']['arithmetic'],
        scope='SFT learner intervals only; all six reserved boards and waits included. No generation or GRPO. '
            'MFU uses an explicitly declared useful-matrix estimate, complete/intersecting update bounds and all six dense BF16 peaks. '
            'DRAM/PCIe are actual device-wide byte counters with complete-sample bounds, including graphics; no interpolation or idle subtraction. '
            'Mean board power uses cumulative energy bounds. Evaluation/export/PM setup are excluded here and retained in whole-worker energy.')
