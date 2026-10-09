"""CPU-only bound, boundary and conservative five-counter accounting checks."""
import copy
import hashlib
import json
from pathlib import Path

import pm_sft_pcie_rank_v1 as rank
import sft_pm_pcie_readout_v1 as reader

HERE = Path(__file__).resolve().parent


def main():
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    old, new = [(HERE / name).read_text() for name in ('pm_pcie_collector_v2.cpp', 'pm_pcie_collector_v3.cpp')]
    assert new.replace('MAX_SAMPLES = 65000', 'MAX_SAMPLES = 25000').replace('seconds <= 60', 'seconds <= 20').replace('at most 60 sampling seconds', 'at most 20 sampling seconds') == old
    checks = ['collector_only_duration_and_sample_allocation_changed']
    source = rank.WORKER.read_text()
    phases = rank.phase_lines(source)
    assert list(phases.values()) == ['forward_start', 'forward_end', 'backward_start', 'backward_end']
    assert set(rank.boundary_lines(source)) == {'start', 'stop'}
    checks.append('actual_pinned_SFT_update_and_existing_FW_BW_boundaries_found')
    try:
        rank.phase_lines(source.replace('phase_start = energy.snapshot()', 'phase_start = None', 1))
    except ValueError:
        checks.append('changed_phase_boundary_rejected')
    else:
        raise AssertionError('Changed phase boundary accepted')
    samples = [{'index': i, 'discard_first': i == 0, 'start_cpu_ns': i * 1000,
                'end_cpu_ns': (i + 1) * 1000, 'metric_values_bytes': [32., 64., 96., 512., 1024.]} for i in range(5)]
    samples[0]['metric_values_bytes'] = [-1., -1., -2., -512., -1024.]
    alignment = {'offset_min_cpu_minus_monotonic_ns': 0, 'offset_max_cpu_minus_monotonic_ns': 100}
    result = reader.contained_five(samples, {'certain_start_ns': 1000, 'certain_end_ns': 4100}, alignment)
    assert result['first_index'] == 2 and result['last_index'] == 3
    assert result['covered_ns'] == 2000 and result['uncovered_certain_scope_ns'] == 1100
    assert result['metric_counts_bytes'] == dict(zip(reader.five.METRICS, [64., 128., 192., 1024., 2048.]))
    assert result['whole_scope_bytes'] is None
    checks.append('uncertain_edges_and_whole_guard0_excluded_without_interpolation')
    def event(name, at):
        return {'event': name, 'token': 'test', 'rank': 2, 'monotonic_before_ns': at,
                'monotonic_after_ns': at + 10, 'energy_monotonic_seconds': (at + 5) / 1e9}
    events = [event(name, at) for name, at in zip(['forward_start', 'forward_end', 'backward_start', 'backward_end'], [1000, 2000, 2200, 4000])]
    assert len(reader.phase_windows(events, 'test', 2, 1)) == 2
    for bad in (events[:-1], list(reversed(events)), [{**row, 'token': 'wrong'} for row in events]):
        try:
            reader.phase_windows(bad, 'test', 2, 1)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid phase ownership accepted')
    checks.append('phase_count_order_token_and_rank_mismatch_rejected')
    raw = []
    for name in ('sample_observation', 'final_sample_before_validation', 'sample'):
        for i in range(2):
            raw.append({'type': name, 'index': i, 'metric_values_bytes': samples[i]['metric_values_bytes'][:]})
    assert len(reader.five.validate_raw_five(raw)) == 2
    for column, value in ((3, -1.), (4, float('nan'))):
        bad = copy.deepcopy(raw)
        for row in bad:
            if row['index']:
                row['metric_values_bytes'][column] = value
        try:
            reader.five.validate_raw_five(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid postguard PCIe metric accepted')
    checks.append('all_five_raw_column_gates_preserved')
    paths = [HERE / name for name in ('pm_pcie_collector_v3.cpp', 'pm_sft_pcie_controller_v1.py',
              'pm_sft_pcie_rank_v1.py', 'pm_sft_pcie_nvml_v1.py', 'sft_pm_pcie_readout_v1.py')]
    proof = {'status': 'PASS CPU-only admission', 'checks': checks, 'GPU_calls': 0,
             'phase_lines': phases, 'source_sha256': {str(path): sha(path) for path in paths},
             'actual_training_capture': 'Unmeasured; requires parent queue admission and strict actual stopped ledger validation'}
    with (HERE / 'pm-sft-pcie-v1-cpu-admission.json').open('x') as stream:
        json.dump(proof, stream, indent=2); stream.write('\n')
    print(json.dumps({'status': proof['status'], 'checks': len(checks), 'GPU_calls': 0}))


if __name__ == '__main__':
    main()
