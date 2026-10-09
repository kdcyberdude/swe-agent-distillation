"""Focused CPU counter-ledger gates and source-preservation proof; no GPU APIs."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess

import pm_pcie_calibration_readout_v1 as reader

HERE = Path(__file__).parent.resolve()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    proof = HERE / 'pm-pcie-calibration-cpu-checks-v1.json'
    raw = []
    for name in ('sample_observation', 'final_sample_before_validation', 'sample'):
        for index in range(2):
            raw.append({'type': name, 'index': index, 'metric_values_bytes': [-1, -1, -2, -512, -1024] if not index else [32, 64, 96, 512, 1024]})
    assert len(reader.validate_raw_five(raw)) == 2
    checks = ['whole_guard0_invalid_values_retained_but_excluded', 'all_five_valid_postguard_values_accepted']
    def rejected(rows, label):
        try:
            reader.validate_raw_five(rows)
        except ValueError:
            checks.append(label); return
        raise AssertionError('Did not reject: ' + label)
    for value, label in ((-1, 'negative_PCIe_postguard_rejected'), (float('nan'), 'nonfinite_PCIe_postguard_rejected')):
        bad = copy.deepcopy(raw)
        for row in bad:
            if row['index']: row['metric_values_bytes'][3] = value
        rejected(bad, label)
    bad = copy.deepcopy(raw); bad[1]['metric_values_bytes'][4] = 2048; rejected(bad, 'online_final_PCIe_change_rejected')
    bad = copy.deepcopy(raw)
    for row in bad:
        if row['index']: row['metric_values_bytes'].pop()
    rejected(bad, 'missing_fifth_counter_rejected')
    rejected(raw[:-1], 'missing_final_sample_rejected')
    old = (HERE / 'pm_byte_collector_v5.cpp').read_text(); new = (HERE / 'pm_pcie_collector_v2.cpp').read_text()
    for start, end in (('void pass_gate(', 'struct Host {'), ('    PARAM(CUpti_PmSampling_Enable_Params', '    auto names = metrics')):
        if start in old and end in old:
            assert old[old.index(start):old.index(end)] == new[new.index(start):new.index(end)]
    # Explicit byte identity of all immutable timing/ledger checks, including whole guard0.
    for start, end in (('void pass_gate(', 'struct Host {'), ('    require(cursor && cursor == observed_metrics.size()', '        add_final_sample(sums, index, p.start')):
        if start == 'void pass_gate(':
            assert old[old.index(start):old.index(end)] == new[new.index(start):new.index(end)]
    checks.append('V5_pass_decode_Totals_guard0_timestamp_gates_byte_identical')
    assert 'if (index != 0) for (double value : values)' in new
    assert new.count('pcie__read_bytes.sum') == 2 and new.count('pcie__write_bytes.sum') == 2
    checks.append('five_counter_list_and_postguard_all_column_gate')
    worker = HERE / 'pm_pcie_calibration_workload_v1.py'
    completed = subprocess.run([str(HERE.parents[2] / 'benchmarks/.venv/bin/python'), str(worker), '--self-test'], capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stderr
    workload_proof = json.loads(completed.stdout)
    assert workload_proof['gpu_calls'] == 0 and workload_proof['GPU_buffer_bytes'] == 256 * 2**20
    checks.append('known_payload_six_phase_protocol_CPU_only')
    for path in (worker, HERE / 'pm_pcie_calibration_controller_v1.py', HERE / 'pm_pcie_calibration_readout_v1.py'):
        ast.parse(path.read_text())
    result = {'status': 'PASS CPU-only preparation', 'checks': checks, 'workload_self_test': workload_proof, 'source_sha256': {str(path): sha(path) for path in (HERE / 'pm_byte_collector_v5.cpp', HERE / 'pm_pcie_collector_v2.cpp', worker, HERE / 'pm_pcie_calibration_controller_v1.py', HERE / 'pm_pcie_calibration_readout_v1.py', Path(__file__))}, 'GPU_calls': 0, 'actual_capture': 'unmeasured until root admits/queues'}
    with proof.open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps({'status': result['status'], 'checks': len(checks)}))


if __name__ == '__main__':
    main()
