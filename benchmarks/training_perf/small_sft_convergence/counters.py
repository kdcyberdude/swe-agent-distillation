"""One active leased device PM collector, rotated while the learner is paused."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
RESEARCH = ROOT / 'benchmarks/training_perf/research'
BUILD = RESEARCH / 'baseline32k-pm20-collector-v1-build'
BINARY = BUILD / 'baseline32k-pm20-collector-v1'
LIBRARIES = '/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1'


def dependencies():
    return [BINARY, RESEARCH / 'baseline32k-pm20-collector-v1.cpp',
        Path(LIBRARIES) / 'host/target-linux-x64/libcupti.so.13.4',
        Path(LIBRARIES) / 'target/linux-desktop-glibc_2_11_3-x64/libnvperf_host.so',
        Path('/usr/lib/x86_64-linux-gnu/libcuda.so.1'), Path('/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1'),
        *[RESEARCH / name for name in ('pm_byte_readout_v1.py', 'pm_pcie_calibration_readout_v1.py',
                                       'sft_pm_prefix_readout_v5.py')]]


def inherited_fds(lab, uuids):
    wanted = {str(lab / 'lease.lock'): 'READ',
              **{str(lab / 'gpu-leases' / (u+'.lock')): 'WRITE' for u in uuids}}
    result = {}
    for entry in Path('/proc/self/fd').iterdir():
        try:
            name = os.readlink(entry)
            if name in wanted:
                lines = Path('/proc/self/fdinfo/'+entry.name).read_text().splitlines()
                if any('FLOCK' in line and wanted[name] in line.split() for line in lines if line.startswith('lock:')):
                    result[name] = int(entry.name)
        except FileNotFoundError:
            continue
    if result.keys() != wanted.keys():
        raise ValueError('Missing inherited exclusive training leases')
    return result


def ready(path):
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size-16384))
        lines = stream.read().splitlines()
    for line in lines:
        try:
            if json.loads(line).get('type') == 'ready':
                return True
        except json.JSONDecodeError:
            continue
    return False


class Collectors:
    def __init__(self, output, uuids, lab, cores):
        self.output, self.uuids, self.lab, self.cores = output, uuids, lab, cores
        self.fds = inherited_fds(lab, uuids)
        self.processes, self.streams = [], []

    def start(self, index, owners):
        if self.processes:
            raise ValueError('Previous PM block is still active')
        for gpu in (1,):
            uuid = self.uuids[gpu]
            directory = self.output / 'pm' / ('block'+str(index)) / ('gpu'+str(gpu))
            directory.mkdir(parents=True, exist_ok=False)
            fds = (self.fds[str(self.lab/'lease.lock')], self.fds[str(self.lab/'gpu-leases'/(uuid+'.lock'))])
            command = [str(BINARY), '--collect', 'gb202' if gpu in (0, 1, 5) else 'ad102',
                str(gpu), *map(str, fds), ','.join(map(str, owners)), '1280', str(directory)]
            stdout = (directory/'capture.jsonl').open('x'); stderr = (directory/'capture.stderr').open('x')
            self.streams.extend((stdout, stderr))
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid,
                LD_LIBRARY_PATH=str(BUILD)+':'+LIBRARIES+'/host/target-linux-x64')
            self.processes.append(subprocess.Popen(command, env=environment, stdout=stdout, stderr=stderr,
                pass_fds=fds, start_new_session=True, preexec_fn=lambda: os.sched_setaffinity(0, self.cores)))
        deadline = time.monotonic()+45
        paths = [self.output/'pm'/('block'+str(index))/('gpu'+str(i))/'capture.jsonl' for i in (1,)]
        while not all(ready(path) for path in paths):
            self.check()
            if time.monotonic() >= deadline:
                raise TimeoutError('Active PM collector guards did not become ready')
            time.sleep(.1)

    def check(self):
        if any(process.poll() is not None for process in self.processes):
            raise RuntimeError('PM collector exited before the learner paused; inspect retained capture.stderr')

    def stop(self, failed=False):
        processes = self.processes
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
        codes = []
        try:
            for process in processes:
                codes.append(process.wait(timeout=60))
        finally:
            for process in processes:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            for stream in self.streams:
                stream.close()
            self.processes, self.streams = [], []
        if not failed and any(code != 0 for code in codes):
            raise RuntimeError('PM finalization failed: '+str(codes))
        return codes
