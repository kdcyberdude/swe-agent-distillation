"""Bounded throughput/energy qualification; unavailable PM counters stay missing."""
import argparse
import ast
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

import small_sft62_sustained_worker as worker

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE/'research'), str(HERE/'research/sft_mfu_20261013')]
from energy_windows import Sampler
from train_v3 import load, write


def reader_source(*, screen):
    path = HERE/'research/small_sft20_sustained_controller_v4.py'
    source = path.read_text()
    name = 'screen_analyze' if screen else 'analyze'
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    source = ast.get_source_segment(source, node)
    # Keep the original actual-event, finite-gradient and work-conservation checks.
    start = source.index('    sys.path.insert(0, str(RESEARCH))')
    end = source.index('    energy = energy_readout', start)
    source = source[:start] + '    counters = []  # No hardware-counter permission; never fabricate coverage.\n' + source[end:]
    edits = [
        ('value.get("fine_observer_version") == 3', 'value.get("fine_observer_version") == 4'),
        ('value.get("grouped_scope_size") == 3', 'value.get("grouped_scope_size") == 1'),
    ]
    if screen:
        edits += [
            ('value["retained_event_count"] == 152 and len(events) == 76',
             'value["retained_event_count"] == 568 and len(events) == 284'),
            ('len(current) == 38', 'len(current) == 142'),
            ('fine_observer_version=3, grouped_scope_size=3, records_per_update=38',
             'fine_observer_version=4, grouped_scope_size=1, records_per_update=142'),
        ]
    else:
        edits += [
            ('records_per_update = 38', 'records_per_update = 142'),
            ('threshold_pct=20', 'threshold_pct=62'),
            ('complete_bytes = all(row["full_window_counter_coverage"] for gpu in counters for row in gpu["windows"])',
             'complete_bytes = False'),
            ('all_windows_over_20_pct=complete and all(row["MFU_lower_pct"] > 20',
             'throughput_all_windows_over_62_pct=bounds["complete600_capture"] and all(row["MFU_lower_pct"] > 62'),
        ]
    return worker.replace_exact(source, edits)


def analyze(output, uuids, *, screen):
    base = load(HERE/'research/small_sft20_sustained_controller_v4.py', 'sft62_readout_base')
    scope = dict(base.__dict__)
    exec(compile(reader_source(screen=screen), __file__+':readout', 'exec'), scope)
    report = scope['screen_analyze' if screen else 'analyze'](output, uuids)
    report.update(hardware_counters_available=False, strict_milestone_qualified=False,
        missing_evidence=['Same-window hardware DRAM/PCIe byte counters'],
        scope='Original useful-work/event bounds and board energy. Throughput evidence only; strict counter qualification remains incomplete.')
    states = [json.loads((output/f'rank{rank}.training-state.json').read_text()) for rank in range(6)]
    if len(states[0]['tensors']) != 400 or any(s['tensors'] != states[0]['tensors'] for s in states[1:]):
        raise ValueError('All400 finite adapter/Adam state hashes must match within the cohort')
    if model_binary_paths(output):
        raise ValueError('Model binary export policy violated')
    report['finite_replica_state_tensors'] = 400
    report['model_binaries_written'] = 0
    return report


def model_binary_paths(output):
    # The original loop retains final gradients as numerical evidence.
    allowed = {output/f'rank{rank}.gradients.safetensors' for rank in range(6)}
    return [path for path in output.rglob('*.safetensors') if path not in allowed]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compressible-extension', type=Path, required=True)
    p.add_argument('--screen-updates', type=int, choices=(2,))
    a = p.parse_args()
    from gpu_queue import UUIDS, terminate
    import pm_sft_pcie_controller_v1 as leases
    uuids = list(UUIDS)
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != uuids:
        raise ValueError('Queue-owned six-GPU UUIDs required')
    descriptors = leases.inherited_leases(leases.LAB, uuids)
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) != 26:
        raise ValueError('24 trainer and two observer CPU cores required')
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(output).free < 4*2**30:
        raise ValueError('Four GiB output reserve required')
    screen = a.screen_updates is not None
    control = output/'pm_sync'
    control.mkdir()
    token = uuid.uuid4().hex
    write(control/'config.json', dict(token=token, measurement='event bounds and board energy only',
        PM_collectors_started=False, hardware_counter_permission=False))
    # This is an explicit observer-only startup, with no claimed collector readiness.
    write(control/'release.json', dict(token=token, status='ready'))
    write(output/'cost.json', dict(decision='Verify original142-bracket observation on the qualified recipe' if screen
        else 'Measure continuous600/all10minute useful MFU against62%, including communication and waits',
        cheaper_evidence='CPU composition cannot verify CUDA event lifetimes' if screen
        else 'Two seeds passed arithmetic and heldout quality; fixed17 updates cannot prove sustained throughput',
        physical_GPUs=list(range(6)), CPU_threads=26, host_RAM_GiB=128,
        controller_seconds=260 if screen else 930, model_binary_exports=False,
        counter_access='Known restricted; no PM profiler retry or driver changes'))
    parent = os.getpid()
    def child():
        os.sched_setaffinity(0, cores[:24])
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
            os._exit(1)
    os.sched_setaffinity(0, cores[24:])
    def interrupted(signum, frame):
        raise InterruptedError('Sustained controller signal '+str(signum))
    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(number, interrupted)
    signal.alarm(260 if screen else 930)
    command = [str(ROOT/'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
        str(HERE/'small_sft62_sustained_worker.py'), '--output', str(output),
        '--candidate', 'optimized', '--attention-cache', '--resident-cache',
        '--compressible-extension', str(a.compressible_extension)]
    if screen:
        command += ['--screen-updates', '2']
    sampler = Sampler(output/'board-energy.jsonl', uuids)
    trainer = None
    receipt = dict(passed=False, command=command, started_utc=datetime.now(timezone.utc).isoformat())
    try:
        with (output/'torchrun.log').open('x') as log:
            trainer = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=tuple(descriptors.values()), preexec_fn=child)
            write(output/'sustained-launch.json', dict(command=command, trainer_pid=trainer.pid,
                trainer_cores=cores[:24], observer_cores=cores[24:], UUIDs=uuids))
            while trainer.poll() is None:
                ranks = [json.loads(path.read_text()) for path in output.glob('rank*.runner.json')]
                pids = {r['pid'] for r in ranks} | {trainer.pid, parent}
                if sum(leases.process_usage(pid)[0] for pid in pids) > 128*2**30:
                    raise RuntimeError('Original128GiB host RSS bound exceeded')
                time.sleep(5)
        if trainer.returncode != 0:
            raise RuntimeError('Sustained trainer failed: '+str(trainer.returncode))
        sampler.close()
        sampler = None
        report = analyze(output, uuids, screen=screen)
        write(output/'throughput-energy-readout.json', report)
        receipt.update(passed=True, strict_milestone_qualified=False)
    finally:
        if trainer is not None and trainer.poll() is None:
            terminate(trainer)
        if sampler is not None:
            sampler.close()
        signal.alarm(0)
        receipt['ended_utc'] = datetime.now(timezone.utc).isoformat()
        write(output/'controller-receipt.json', receipt)


if __name__ == '__main__':
    main()
