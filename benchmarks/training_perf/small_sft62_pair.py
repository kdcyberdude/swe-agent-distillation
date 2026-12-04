"""Cold matched17 time/board-energy and original two-seed heldout quality."""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

from gpu_queue import UUIDS, group_processes, terminate
from small_sft62_state_channel import Receiver
from small_sft62_pair_quality import INITIALS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE/'research'), str(HERE/'research/sft_mfu_20261013')]
from energy_windows import Sampler, readout as energy_readout
import pm_sft_pcie_controller_v1 as leases

WORK = 2590246697959424


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def train(mode, seed, output, extension, cores, descriptors, deadline):
    channel = Receiver()
    command = [str(ROOT/'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
        str(HERE/'small_sft62_pair_worker.py'), '--mode', mode, '--seed', str(seed),
        '--output', str(output), '--state-socket', str(channel.path), '--state-token', channel.token]
    if mode == 'current':
        command += ['--extension', str(extension)]
    caches = {key:str(output/'cache'/name) for key,name in (
        ('TRITON_CACHE_DIR','triton'), ('CUDA_CACHE_PATH','cuda'),
        ('TORCHINDUCTOR_CACHE_DIR','inductor'), ('TMPDIR','tmp'))}
    for path in caches.values():
        Path(path).mkdir(parents=True, exist_ok=False)
    process, received = None, None
    controller_pid = os.getpid()
    def child():
        os.sched_setaffinity(0, cores)
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != controller_pid:
            os._exit(1)
    started = time.monotonic_ns()
    try:
        with output.with_suffix('.log').open('x') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=descriptors,
                env=dict(os.environ, **caches),
                preexec_fn=child)
            while process.poll() is None:
                if time.monotonic() > deadline or (time.monotonic_ns()-started)/1e9 > 630:
                    raise TimeoutError('Bounded matched17 training phase')
                if sum(group_processes(process.pid).values()) + leases.process_usage(os.getpid())[0] > 128*2**30:
                    raise RuntimeError('Original128GiB total host RSS bound')
                rank = output/'rank2.runner.json'
                if received is None and rank.exists():
                    received = channel.receive(read(rank)['pid'])
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        ended = time.monotonic_ns()
        if process.returncode != 0 or received is None:
            raise RuntimeError('Matched17 worker or actual RAM handoff failed')
        result = read(output/'result.json')
        if (result['measured_loop']['updates'] != 17 or result['diagnostic_timing']
                or result['useful_model_training_flops_estimate'] != WORK or result['lora_rank'] != 32
                or result['lora_alpha'] != 64 or result['precision'] != 'BF16'
                or {r['initial_adapter_sha256'] for r in result['per_rank']} != {INITIALS[seed]}):
            raise ValueError('Original work, real17 Adam steps and exact seed initialization required')
        states = [read(output/f'rank{rank}.training-state.json') for rank in range(6)]
        if len(states[0]['tensors']) != 400 or any(s['tensors'] != states[0]['tensors'] for s in states[1:]):
            raise ValueError('All400 finite replica state hashes required')
        from small_sft62_sustained import model_binary_paths
        if model_binary_paths(output):
            raise ValueError('Model binary disk export policy violated')
        descriptor, record = received
        actual_hash = hashlib.sha256(Path('/proc/self/fd', str(descriptor)).read_bytes()).hexdigest()
        metadata = output/'rank2.training-state.json'
        if actual_hash != record['state_sha256'] or hashlib.sha256(metadata.read_bytes()).hexdigest() != record['metadata_sha256']:
            raise ValueError('Transferred actual state and metadata changed')
        return dict(mode=mode, seed=seed, command=command, start_ns=started, end_ns=ended,
            seconds=(ended-started)/1e9, result_path=str(output/'result.json'),
            metadata_path=str(metadata), RAM_state_sha256=actual_hash,
            metadata_sha256=record['metadata_sha256'], model_binary_disk_exports=0,
            initially_empty_compile_caches=caches), descriptor
    except BaseException:
        if received is not None:
            os.close(received[0])
        raise
    finally:
        if process is not None and process.poll() is None:
            terminate(process)
        channel.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--extension', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != list(UUIDS):
        raise ValueError('Exact queue-owned six training UUIDs required')
    descriptors = tuple(leases.inherited_leases(leases.LAB, list(UUIDS)).values())
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) != 26:
        raise ValueError('24 trainer and two measurement CPU cores required')
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(output).free < 4*2**30:
        raise ValueError('FourGiB output reserve required')
    os.sched_setaffinity(0, cores[24:])
    def interrupted(number, frame):
        raise InterruptedError('Matched quality controller signal '+str(number))
    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(number, interrupted)
    signal.alarm(2000)
    deadline = time.monotonic()+1950
    write(output/'cost.json', dict(decision='Fresh matched17 cold-job costs and original two-seed heldout NLL after artifact deletion',
        cheaper_evidence='Sustained throughput and CPU semantic checks cannot establish heldout noninferiority or whole-job energy',
        queue_seconds=2100, controller_seconds=2000, per_training_phase_seconds=630, seeds=[7,11],
        CPU_threads=26, math_threads=4, host_RAM_GiB=128, GPU6_excluded=True,
        model_binary_disk_exports=0, RAM_state_limit_MiB=50, output_limit_GiB=4,
        quality='Original44examples/23repos/2850targets,10000bootstrap draws, upper95 deltaNLL <=+.01'))
    sampler = Sampler(output/'board-energy.jsonl', list(UUIDS))
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), passed=False, seeds=[])
    try:
        time.sleep(.25)
        for seed in (7, 11):
            cases, held = [], []
            try:
                for mode in ('native', 'current'):
                    case, descriptor = train(mode, seed, output/f'{mode}-seed{seed}', a.extension,
                        cores[:24], descriptors, deadline)
                    cases.append(case)
                    held.append(descriptor)
                    if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > 4*2**30:
                        raise RuntimeError('Declared fourGiB output bound exceeded')
                    time.sleep(.25)
                    case['board_energy'] = energy_readout(output/'board-energy.jsonl', list(UUIDS),
                        case['start_ns'], end_ns=case['end_ns'])['windows'][0]
                    write(output/f'{mode}-seed{seed}.cost.json', case)
                before, after = [read(Path(case['result_path'])) for case in cases]
                identity = ('model', 'model_config_sha256', 'checkpoint_header_sha256', 'checkpoint_bytes',
                    'huggingface_revision', 'precision', 'torch', 'transformers', 'uuids', 'world_size',
                    'assignment', 'example_order', 'inputs_sha256', 'lora_rank', 'lora_alpha')
                if any(before[key] != after[key] for key in identity):
                    raise ValueError('Matched model, runtime, documents and optimizer cohort required')
                norms = []
                for rank in range(6):
                    original, current = before['per_rank'][rank]['rows'][1:], after['per_rank'][rank]['rows'][1:]
                    norms.extend(dict(rank=rank, update=i+1,
                        relative_difference=abs(b['adapter_grad_norm']-c['adapter_grad_norm'])/max(abs(b['adapter_grad_norm']),1e-30))
                        for i,(b,c) in enumerate(zip(original,current)))
                quality = output/f'quality-seed{seed}'
                command = [str(ROOT/'benchmarks/.venv/bin/python'), str(HERE/'small_sft62_pair_quality.py'),
                    '--seed', str(seed), '--control-fd', str(held[0]), '--candidate-fd', str(held[1]),
                    '--control-metadata', cases[0]['metadata_path'], '--candidate-metadata', cases[1]['metadata_path'],
                    '--output', str(quality)]
                with (output/f'quality-seed{seed}.log').open('x') as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                        timeout=min(200,max(1,deadline-time.monotonic())),
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=UUIDS[2], OMP_NUM_THREADS='2', MKL_NUM_THREADS='2'),
                        pass_fds=(*descriptors,*held))
                if result.returncode:
                    raise RuntimeError('Original native heldout scorer failed')
                score = read(quality/'quality.json')
                row = dict(seed=seed, cases=cases, quality_path=str(quality/'quality.json'),
                    upper95_delta_NLL=score['paired_repository_uncertainty']['upper95_nats_per_token'],
                    heldout_noninferiority_pass=score['paired_repository_uncertainty']['pilot_noninferiority_pass'],
                    gradient_norm_screen_5pct_pass=all(r['relative_difference'] <= .05 for r in norms),
                    gradient_norm_trajectory=norms, wholejob_speedup=cases[0]['seconds']/cases[1]['seconds'],
                    board_energy_reduction_lower_fraction=1-cases[1]['board_energy']['joules_upper']/cases[0]['board_energy']['joules_lower'])
                report['seeds'].append(row)
                write(output/'result.json', report)
                if not row['heldout_noninferiority_pass'] or not row['gradient_norm_screen_5pct_pass']:
                    raise ValueError('Original quality or5percent norm screen failed; no promotion')
            finally:
                for descriptor in held:
                    os.close(descriptor)
        report.update(passed=True, finished_utc=datetime.now(timezone.utc).isoformat(),
            scope='Exact matched17 native/current cold launches through process exit and original heldout NLL. Board energy includes all six allocated GPUs; CPU/RAM/PSU and separate scoring excluded. No convergence or repair claim.')
        write(output/'result.json', report)
    finally:
        sampler.close()
        signal.alarm(0)


if __name__ == '__main__':
    main()
