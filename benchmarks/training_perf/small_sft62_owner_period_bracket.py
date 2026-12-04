"""One controlled original/deferred/original full counter/model screen."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extension',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--CPU-job',type=Path,required=True)
    a = p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    read = lambda path:json.loads(path.read_text())
    if read(a.CPU_job/'receipt.json').get('exit_code') != 0 or not read(a.CPU_job/'worker/result.json')['passed']:
        raise ValueError('Actual deferred C++/header/controller/prefix CPU proof required')
    for name,expected in read(a.CPU_job/'job.json')['source_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError('CPU-pinned source changed: '+name)
    sys.path.insert(0,str(HERE/'research'))
    from gpu_queue import UUIDS
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB,list(UUIDS)).values())
    cases = []
    for name,deferred in (('before',False),('candidate',True),('after',False)):
        script = 'small_sft62_owner_period_counters.py' if deferred else 'small_sft62_pm100_counters.py'
        build = a.CPU_job/'worker/collector' if deferred else a.build
        command = [sys.executable,str(HERE/script),'--output',str(a.output/name),
            '--extension',str(a.extension),'--build',str(build),'--screen-updates','2']
        if not deferred: command.append('--baseline')
        with (a.output/(name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
                timeout=300,check=True,pass_fds=descriptors)
        folder = a.output/name
        measurement,result = read(folder/'measurement.json'),read(folder/'result.json')
        if (not measurement['passed'] or measurement['records_per_update'] != 142
                or measurement['finite_replica_state_tensors'] != 400
                or measurement['model_binaries_written'] != 0 or len(measurement['counters']) != 6
                or result['measured_loop']['updates'] != 2):
            raise ValueError('Original full model/counter/event/state/resource guards required')
        core = []
        for rank in range(6):
            rows = read(folder/f'rank{rank}.json')['rows'][1:]
            core.append(statistics.mean(row['forward_seconds']+row['backward_seconds'] for row in rows))
        cases.append(dict(name=name,mean_update_seconds=result['measured_loop']['mean_update_seconds'],
            max_rank_forward_backward_seconds=max(core),full_six_counter_integrity=True,
            finite_replica_state_tensors=400,model_binary_exports=0))
    before,candidate,after = cases
    savings = [x['mean_update_seconds']-candidate['mean_update_seconds'] for x in (before,after)]
    core_savings = [x['max_rank_forward_backward_seconds']-candidate['max_rank_forward_backward_seconds'] for x in (before,after)]
    drift = abs(before['mean_update_seconds']-after['mean_update_seconds'])
    core_drift = abs(before['max_rank_forward_backward_seconds']-after['max_rank_forward_backward_seconds'])
    # Full timing stays authoritative. Core phase numbers diagnose the known
    # one-time update2 state-check variance and never replace its elapsed cost.
    material = min(savings) > max(.037289,drift)
    (a.output/'result.json').write_text(json.dumps(dict(passed=True,
        performance_gate_passed=material,cases=cases,saving_seconds_before_after=savings,
        control_drift_seconds=drift,core_diagnostic_savings_seconds=core_savings,
        core_control_drift_seconds=core_drift,materiality_floor_seconds=.037289,
        scope='One10Hz/1Hz/10Hz-owner two-update counter/model bracket. Original10ms hardware sampling/100msdecode/byte/timestamp/image/prefix/cap checks retained; owner polling1Hz with forcedStop/setup checks, parent1Hz andexclusive leases unchanged; model arithmetic unchanged and every training/checkpoint/wait cost timed. No600 or new training-quality claim.'),indent=2)+'\n')
