"""Ten-second passive counter/owner preflight; no training or CUDA workload."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import pm_sft_pcie_controller_v1 as base
import pm_pcie_calibration_readout_v1 as five
import sft_pm_prefix_readout_v5 as strict


def run(output):
    output.mkdir(exist_ok=False)
    snapshot = base.sample(base.LAB)
    leases = base.inherited_leases(base.LAB, base.UUIDS)
    build = HERE / 'baseline32k-grpo-pm100-collector-v1-build'
    assert len(os.sched_getaffinity(0)) == 2
    processes, handles = {}, []
    started = time.monotonic()
    report = dict(scope='Passive ten-second device-wide counter integrity and owner screen; no training MFU or bandwidth baseline.', owners_before=snapshot)
    try:
        for gpu in range(6):
            graphics = {o['pid'] for o in snapshot['gpus'][gpu]['owners'] if o['type'] == 'G'}
            base.owner_gate(snapshot, gpu, graphics, set())
            directory = output / f'gpu{gpu}'
            directory.mkdir()
            fds = (leases[str(base.LAB/'lease.lock')], leases[str(base.LAB/'gpu-leases'/f'{base.UUIDS[gpu]}.lock')])
            stdout, stderr = [(directory/name).open('x') for name in ('capture.jsonl', 'capture.stderr')]
            handles.extend([stdout, stderr])
            command = [str(build/'baseline32k-grpo-pm100-collector-v1'), '--collect', 'gb202' if gpu in (0,1,5) else 'ad102', str(gpu), *map(str,fds), ','.join(map(str,sorted(graphics))), '10', str(directory)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=base.UUIDS[gpu], LD_LIBRARY_PATH=str(build)+':/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64')
            processes[gpu] = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr, pass_fds=fds, start_new_session=True)
        for process in processes.values():
            process.wait(timeout=max(1, 45-(time.monotonic()-started)))
        assert all(p.returncode == 0 for p in processes.values()), 'Collector rejected passive capture; inspect retained owner/error records'
        for handle in handles:
            handle.flush()
        report['counter_checks'] = []
        for gpu in range(6):
            directory = output / f'gpu{gpu}'
            rows = [json.loads(line) for line in (directory/'capture.jsonl').read_text().splitlines()]
            samples = five.validate_raw_five(rows)
            strict.capture_integrity(five.projected_dram(rows))
            assert base.sha(directory/'counter-image-before-final.bin') == base.sha(directory/'counter-image.bin')
            report['counter_checks'].append(dict(gpu=gpu, samples=len(samples), alignment=strict.clock_alignment(rows)))
        report['passed'] = True
    except BaseException as error:
        report.update(passed=False, error=type(error).__name__+': '+str(error))
        raise
    finally:
        for p in processes.values():
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(timeout=5)
        for handle in handles:
            handle.close()
        report.update(seconds=time.monotonic()-started, exit_codes={str(gpu):p.returncode for gpu,p in processes.items()})
        base.write(output/'summary.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        run(args.output)
    else:
        print('{"default_off":true,"GPU_calls":0}')
