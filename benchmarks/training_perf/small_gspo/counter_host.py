"""Leased six-device passive CUPTI byte sampling for a bounded RL window."""
import hashlib
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import xml.etree.ElementTree as XML

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT/'grpo_workstation_lab/orchestration'
BUILD = ROOT/'benchmarks/training_perf/research/baseline32k-pm20-collector-v1-build'
BINARY = BUILD/'baseline32k-pm20-collector-v1'
BINARY_SHA = '2744ff5cfaa566fd630d484700bbfabb6fadf746e7674ff4da4e72992801fcfd'
UUIDS = ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
    'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
    'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011']


def completed_bounded_capture(path, returncode, elapsed, seconds):
    """A long final RL cycle may continue after the fixed collector lifetime."""
    if returncode != 0 or elapsed < seconds:
        raise RuntimeError('Byte collector failed or ended before its bounded capture lifetime')
    with Path(path).open('rb') as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell()-2*2**20))
        rows = []
        for index, line in enumerate(stream.read().splitlines()):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if index:
                    raise
                continue  # The first line may begin in the middle of a record.
    final = [row for row in rows if row.get('type') == 'finalization_end']
    summary = [row for row in rows if row.get('type') == 'summary']
    if not (len(final) == len(summary) == 1 and final[0].get('counter_image_unchanged')
            and final[0].get('all_metric_values_match_online')
            and final[0].get('strict_final_intervals_valid')
            and summary[0].get('covered_ns', 0) >= 900*10**9):
        raise RuntimeError('Completed byte capture lacks finalized counters covering at least900 seconds')
    return dict(exit_code=returncode, elapsed_since_launch=elapsed, bounded_seconds=seconds,
                covered_seconds=summary[0]['covered_ns']/1e9,
                requested_ROI_coverage_requires_final_readout=True)


def inherited_fds():
    wanted = {str(LAB/'lease.lock'), *[str(LAB/'gpu-leases'/(u+'.lock')) for u in UUIDS]}
    found = {}
    for item in Path('/proc/self/fd').iterdir():
        try:
            target = os.readlink(item)
        except FileNotFoundError:
            continue
        if target in wanted:
            found[target] = int(item.name)
    if set(found) != wanted:
        raise RuntimeError('All six queue-inherited GPU leases are required for controlled measurements')
    return found


def allowed_owners(cid):
    allowed = set()
    if cid is not None:
        rows = subprocess.check_output(['docker', 'top', cid, '-eo', 'pid'], text=True, timeout=10).splitlines()[1:]
        allowed.update(int(row.strip()) for row in rows)
    document = XML.fromstring(subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True, timeout=10))
    for index, gpu in enumerate(document.findall('gpu')[:6]):
        if gpu.findtext('uuid') != UUIDS[index]:
            raise RuntimeError('Physical GPU inventory changed')
        for process in gpu.findall('processes/process_info'):
            pid = int(process.findtext('pid'))
            if process.findtext('type') == 'G':
                allowed.add(pid)
            elif pid not in allowed:
                raise RuntimeError('Foreign compute owner on reserved device: '+str(pid))
    return sorted(allowed)


class Counters:
    def __init__(self, durable, output, cid, record, plan):
        self.durable, self.output, self.cid, self.record = Path(durable), Path(output), cid, record
        self.processes, self.streams = [], []
        self.launch_times, self.completed_captures = [], {}
        self.started = False
        self.cores = sorted(os.sched_getaffinity(0))[:2]
        self.fds = inherited_fds()
        if hashlib.sha256(BINARY.read_bytes()).hexdigest() != BINARY_SHA:
            raise RuntimeError('Retained byte collector binary changed')
        self.directory = Path('/alex/gemma_swe_artifacts/small_gspo_20261015/hardware')/plan['queue_label']
        self.record['byte_counters'] = dict(output=str(self.directory), binary=str(BINARY),
            binary_sha256=BINARY_SHA, period_ns=20000000, GPU_indices=list(range(6)),
            scope='Device-wide sampled bytes; declared desktop graphics remain included. '
                'Uncovered edges and intervals are reported separately. No attribution to kernels or wire efficiency.')

    def start(self, seconds=1280):
        self.capture_seconds = seconds
        allowed = allowed_owners(self.cid)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.started = True
        environment = dict(os.environ, LD_LIBRARY_PATH=str(BUILD)+
            ':/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64')
        for gpu, uuid in enumerate(UUIDS):
            directory = self.directory/('gpu'+str(gpu))
            directory.mkdir()
            stdout = (directory/'capture.jsonl').open('x')
            stderr = (directory/'capture.stderr').open('x')
            self.streams.extend([stdout, stderr])
            fds = (self.fds[str(LAB/'lease.lock')], self.fds[str(LAB/'gpu-leases'/(uuid+'.lock'))])
            command = [str(BINARY), '--collect', 'gb202' if gpu in (0, 1, 5) else 'ad102',
                str(gpu), *map(str, fds), ','.join(map(str, allowed)), str(seconds), str(directory)]
            cores = set(self.cores)
            parent_pid = os.getpid()
            def prepare_child():
                # A killed controller must not leave samplers holding its leases.
                if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != parent_pid:
                    raise RuntimeError('Counter parent-death binding failed')
                os.sched_setaffinity(0, cores)
            self.launch_times.append(time.monotonic())
            process = subprocess.Popen(command, env={**environment, 'CUDA_VISIBLE_DEVICES': uuid},
                stdout=stdout, stderr=stderr, pass_fds=fds, start_new_session=True,
                preexec_fn=prepare_child)
            self.processes.append(process)
        self.record['byte_counters'].update(allowed_host_PIDs=allowed,
            collector_PIDs=[p.pid for p in self.processes], CPU_ids=self.cores)
        deadline = time.monotonic()+30
        while True:
            if any(p.poll() is not None for p in self.processes):
                raise RuntimeError('A byte collector failed during startup; retained stderr: '+str(self.directory))
            ready = all('"type":"ready"' in (self.directory/('gpu'+str(gpu))/'capture.jsonl').read_text()
                for gpu in range(6))
            if ready:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError('All six byte collectors did not become ready')
            time.sleep(.1)

    def poll(self):
        if not self.started and (self.durable/'measurement-request.json').exists():
            try:
                self.start()
                ready = dict(all_six_ready=True, ready_monotonic_ns=time.monotonic_ns(),
                    counter_directory=str(self.directory))
            except BaseException as error:
                ready = dict(all_six_ready=False, error=str(error))
                self.write_ready(ready)
                raise
            self.write_ready(ready)
        if self.started:
            for gpu, process in enumerate(self.processes):
                code = process.poll()
                if code is not None and gpu not in self.completed_captures:
                    self.completed_captures[gpu] = completed_bounded_capture(
                        self.directory/('gpu'+str(gpu))/'capture.jsonl', code,
                        time.monotonic()-self.launch_times[gpu], self.capture_seconds)
            size = sum(p.stat().st_size for p in self.directory.rglob('*') if p.is_file())
            if size > 4*2**30:
                raise RuntimeError('Bounded4GiB hardware trace budget exceeded')

    def write_ready(self, ready):
        temporary = self.durable/'measurement-ready.tmp.json'
        temporary.write_text(json.dumps(ready)+'\n')
        os.replace(temporary, self.durable/'measurement-ready.json')

    def close(self):
        for process in self.processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
        errors = []
        for process in self.processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            if process.returncode != 0:
                errors.append(dict(pid=process.pid, exit_code=process.returncode))
        for stream in self.streams:
            stream.close()
        self.record['byte_counters'].update(started=self.started,
            exit_codes=[p.returncode for p in self.processes], errors=errors,
            completed_bounded_captures=self.completed_captures,
            closed=True, raw_metadata_and_images_retained=True)
        if errors:
            raise RuntimeError('Byte counter finalization failed: '+str(errors))


def start_counter_host(durable, output, cid, record, plan):
    return Counters(durable, output, cid, record, plan)
