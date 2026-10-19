"""Controlled original observer before/RMS/after cost gate; all original work/state."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--extension', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(HERE/'research'))
    from gpu_queue import UUIDS
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB, list(UUIDS)).values())
    cases = []
    for name in ('before', 'candidate', 'after'):
        script = 'small_sft62_residual_sustained.py' if name == 'candidate' else 'small_sft62_sustained.py'
        output = a.output/name
        command = [sys.executable, str(HERE/script), '--output', str(output),
            '--compressible-extension', str(a.extension), '--screen-updates', '2']
        with (a.output/(name+'.log')).open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                timeout=280, check=True, pass_fds=descriptors)
        result = json.loads((output/'result.json').read_text())
        readout = json.loads((output/'throughput-energy-readout.json').read_text())
        if (not readout['passed'] or readout['records_per_update'] != 142
                or readout['finite_replica_state_tensors'] != 400
                or readout['model_binaries_written'] != 0 or result['measured_loop']['updates'] != 2):
            raise ValueError('Original observed full work/state gates required')
        if name == 'candidate':
            for rank in range(6):
                proof = json.loads((output/f'rank{rank}.residual-rms.json').read_text())
                if not proof['owner_restored'] or len(proof['bindings']) != 1:
                    raise ValueError('One actual restored RMS binding required')
                binding = proof['bindings'][0]
                if not binding['restored'] or binding['enabled'] != (rank in (2,3,4)):
                    raise ValueError('Actual source-only RMS selection required')
                if binding['enabled'] and (binding['root_pre_attention_fused']
                        or set(binding['pre']) != {'attention','MLP'}
                        or set(binding['post']) != {'attention','MLP','PLE'}):
                    raise ValueError('Original root-fanout and branch coverage required')
        cases.append(dict(name=name, mean_update_seconds=result['measured_loop']['mean_update_seconds'],
            original142brackets_passed=True, finite_replica_state_tensors=400, model_binary_exports=0))
    before, candidate, after = [row['mean_update_seconds'] for row in cases]
    drift = abs(before-after)
    savings = [before-candidate,after-candidate]
    passed = min(savings) > max(.037289,drift) and candidate < 3.7165886084630055
    (a.output/'result.json').write_text(json.dumps(dict(passed=passed, cases=cases,
        saving_seconds_before_after=savings, control_drift_seconds=drift,
        materiality_floor_seconds=.037289, target62_max_update_seconds=3.7165886084630055,
        scope='Original2ms142bracket observer plus source-only prepared RMS fusion. Complete two-update before/candidate/after cost gate only; no600/quality qualification'), indent=2)+'\n')
