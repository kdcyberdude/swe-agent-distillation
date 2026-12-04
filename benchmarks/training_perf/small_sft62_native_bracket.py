"""Six-GPU before/native-query/after two-update observer cost screen."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from gpu_queue import UUIDS

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'research'))
import pm_sft_pcie_controller_v1 as leases

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compressible-extension', type=Path, required=True)
    p.add_argument('--completion-extension', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') != list(UUIDS):
        raise ValueError('Original six-GPU reservation required')
    descriptors = tuple(leases.inherited_leases(leases.LAB,list(UUIDS)).values())
    if len(os.sched_getaffinity(0)) != 26:
        raise ValueError('Original26CPU reservation required')
    a.output.mkdir(parents=True, exist_ok=False)
    parent = os.getpid()
    def child():
        if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0) != 0 or os.getppid() != parent:
            os._exit(1)
    cases = []
    for name in ('control_before','native_query','control_after'):
        entry = 'small_sft62_native_sustained.py' if name == 'native_query' else 'small_sft62_sustained.py'
        output = a.output/name
        command = [sys.executable,str(HERE/entry),'--output',str(output),
            '--compressible-extension',str(a.compressible_extension),'--screen-updates','2']
        if name == 'native_query':
            command += ['--completion-extension',str(a.completion_extension)]
        with (a.output/(name+'.log')).open('x') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=280,
                pass_fds=descriptors,preexec_fn=child)
        if result.returncode:
            raise RuntimeError('Actual observed model screen failed: '+name)
        measured = json.loads((output/'result.json').read_text())
        readout = json.loads((output/'throughput-energy-readout.json').read_text())
        if (not readout['passed'] or readout['records_per_update'] != 142
                or readout['finite_replica_state_tensors'] != 400 or readout['model_binaries_written'] != 0
                or measured['measured_loop']['updates'] != 2):
            raise ValueError('Original full observed work and state checks required')
        backends = [json.loads((output/f'rank{rank}.observer.json').read_text())['query_policy'].get('event_query_backend') for rank in range(6)]
        if name == 'native_query' and not all(v and v.startswith('Native thread') for v in backends):
            raise ValueError('Native query backend was not actually installed on all6ranks')
        cases.append(dict(name=name, command=command, mean_update_seconds=measured['measured_loop']['mean_update_seconds'],
            measured_loop=measured['measured_loop'], original142brackets_passed=True,
            finite_replica_state_tensors=400, native_backend_installed=name=='native_query'))
    before, candidate, after = [row['mean_update_seconds'] for row in cases]
    drift = abs(before-after)
    savings = [before-candidate,after-candidate]
    passed = min(savings) > max(.037289,drift) and candidate < 3.7165886084630055
    report = dict(completed=True,cost_gate_passed=passed,cases=cases,
        saving_seconds_before_after=savings, control_drift_seconds=drift,
        original_materiality_floor_seconds=.037289, target62_max_update_seconds=3.7165886084630055,
        scope='Full original six-GPU objective/142bracket observer with actual2ms queries, before/native/after. Model arithmetic unchanged; all communication/waits included. Screen only, no600/quality/counter milestone claim.')
    (a.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(completed=True,cost_gate_passed=passed,savings_ms=[1000*v for v in savings])))
