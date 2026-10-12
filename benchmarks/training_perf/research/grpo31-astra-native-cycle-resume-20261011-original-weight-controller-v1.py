"""Default-off delegated root controller; no authority, queue or GPU action on import."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time

HERE = Path(__file__).resolve().parent
WORKER = HERE / 'grpo31-astra-native-cycle-resume-20261011-original-weight-worker-v1.py'
OPERATION = HERE / 'grpo31-astra-native-cycle-resume-20261011-resident-vjp-v1.py'
INVERSE = HERE / 'grpo31-astra-native-cycle-resume-20261011-original-weight-operation-prep-v1.py'
UUID = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
LIMITS = {'physical_gpu': 0, 'gpu_uuid': UUID, 'cpu_threads': 1, 'RAM_bytes': 4*2**30,
          'device_bytes': 4*2**30, 'queue_seconds': 180, 'controller_seconds': 170,
          'worker_seconds': 150, 'output_bytes': 2*2**20, 'log_bytes': 512*2**10}


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Reader:
    def __init__(self):
        self.total = 0
        self.pins = []

    def read(self, path, cap=2**20):
        path = Path(path)
        require(path.is_absolute() and path.resolve() == path, 'Canonical absolute input')
        before = path.stat()
        require(0 < before.st_size <= cap and self.total + before.st_size <= 64*2**20, 'Bounded source/metadata input')
        with path.open('rb') as stream:
            raw = stream.read(before.st_size + 1)
        self.total += len(raw)
        after = path.stat()
        require(signature(before) == signature(after) and len(raw) == before.st_size, 'Stable input identity')
        self.pins.append({'path': str(path), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()})
        return raw

    def linked(self, ref):
        require(set(ref) == {'path', 'bytes', 'sha256'}, 'Exact metadata reference')
        raw = self.read(ref['path'])
        require(self.pins[-1] == ref, 'Root linked metadata changed')
        return json.loads(raw)


def signature(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def identity(pid):
    root = Path('/proc') / str(pid)
    fields = (root / 'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'start_ticks': int(fields[19]), 'cgroup': (root / 'cgroup').read_text(),
            'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}


def validate(ap, *, own_sha, boot, now, cpu, cvd, output):
    require(ap['schema'] == 'grpo31_original_weight_controller_root_delegation_v1'
            and ap['root_authorized_once'] is True and ap['original_weight_only'] is True
            and ap['source_library_closure_approved'] is True, 'Explicit root delegated original-weight admission')
    require(ap['boot_id'] == boot and ap['issued_unix'] <= now < ap['expires_unix']
            and 0 < ap['expires_unix']-ap['issued_unix'] <= 600, 'Current bounded root admission')
    require(ap['limits'] == LIMITS and ap['queued_gpu_uuid'] == UUID and cvd == UUID,
            'Exact queued GPU0 UUID and fixed operation limits')
    require(type(ap['cpu']) is int and cpu == {ap['cpu']}, 'Exact one queued CPU')
    require(ap['output_directory'] == str(output) and output.is_absolute() and output.resolve() == output
            and not output.exists(), 'Fresh root bound output directory')
    job = Path(ap['queue_job_directory'])
    require(job.is_absolute() and job.resolve() == job and job.is_dir()
            and output == job / 'worker' / 'original-weight-vjp', 'Exact root bound queue job/output ancestry')
    require(ap['source_sha256'].get(str(Path(__file__).resolve())) == own_sha,
            'Exact controller self pin required')
    require({str(WORKER), str(OPERATION), str(INVERSE)} <= set(ap['source_sha256']) and len(ap['source_sha256']) <= 32,
            'Bounded exact worker/source closure')


def make_permit(ap, parent, now, output):
    return {'schema': 'grpo31_original_weight_operation_root_permit_v1', 'execution_admitted': True,
        'original_weight_only': True, 'parent_identity': parent, 'worker_cgroup': parent['cgroup'],
        'expires_unix': now + 180, 'physical_gpu': 0, 'gpu_uuid': UUID, 'cpu': ap['cpu'],
        'wall_seconds': 150, 'device_additional_bytes': 2*2**30, 'device_reserve_bytes': 2*2**30,
        'output': str(output / 'result.json'), 'source_sha256': ap['source_sha256'],
        'review_sha256': ap['independent_review']['sha256'],
        'library_authority_sha256': ap['library_authority']['sha256'],
        'lease_authority_sha256': ap['lease_authority']['sha256'],
        'checkpoint_witness':ap['_checkpoint_witness'], 'config_sha256':ap['config_sha256']}


def write(path, value):
    raw = (json.dumps(value, indent=2, allow_nan=False)+'\n').encode()
    require(len(raw) <= 128*2**10, 'Bounded controller metadata')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def create_output(ap, output):
    job = Path(ap['queue_job_directory'])
    require(job.is_absolute() and job.resolve() == job and job.is_dir()
            and ap['output_directory'] == str(output)
            and output == job / 'worker' / 'original-weight-vjp' and output.resolve() == output,
            'Exact canonical root bound queue output ancestry before creation')
    output.parent.mkdir(mode=0o700, exist_ok=True)
    output.mkdir(mode=0o700)


def drain_group(process):
    # The fresh session/group is allocated only by this controller. It remains
    # owned until all descendants exit; no external PID or name is accepted.
    for sig, seconds in ((signal.SIGTERM, 3), (signal.SIGKILL, 3)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        until = time.monotonic()+seconds
        while time.monotonic() < until:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(.05)
    process.poll()
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return True
    return False


def interrupted(signum, frame):
    raise TimeoutError('Root controller interrupted: '+str(signum))


def run(args):
    reader = Reader()
    raw = reader.read(args.ap)
    require(hashlib.sha256(raw).hexdigest() == args.ap_sha256, 'Root AP bytes changed')
    ap = json.loads(raw)
    own_sha = hashlib.sha256(reader.read(Path(__file__).resolve())).hexdigest()
    parent = identity(os.getpid())
    output = Path(args.output)
    validate(ap, own_sha=own_sha, boot=parent['boot_id'], now=time.time(),
             cpu=set(os.sched_getaffinity(0)), cvd=os.environ.get('CUDA_VISIBLE_DEVICES'), output=output)
    for path, digest in ap['source_sha256'].items():
        require(Path(path).suffix == '.py', 'Source pins only; no DSO hash reads')
        require(hashlib.sha256(reader.read(path, 8*2**20)).hexdigest() == digest, 'Current source differs')
    review = reader.linked(ap['independent_review'])
    require(review['passed'] is True and review['blockers'] == []
            and all(review['source_sha256'].get(path) == sha for path, sha in ap['source_sha256'].items()),
            'Exact independent source review required')
    witness = reader.linked(ap['checkpoint_witness'])
    require(witness['schema'] == 'grpo31_original_weight_header_witness_v1'
            and witness['root_header_verified'] is True
            and review['checkpoint_witness_sha256'] == ap['checkpoint_witness']['sha256']
            and review['config_sha256'] == ap['config_sha256'],
            'Independent review must bind actual root header witness')
    ap['_checkpoint_witness'] = witness
    library = reader.linked(ap['library_authority'])
    require(library['passed'] is True and library['boot_id'] == parent['boot_id'], 'Current library lineage')
    for descriptor in library['libraries'].values():
        stat = Path(descriptor['path']).stat()
        require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == descriptor['stat']
                and len(descriptor['sha256']) == 64, 'Retained full library content identity changed')
    interpreter = reader.linked(library['interpreter_identity'])
    stat = Path(interpreter['path']).stat()
    require(interpreter['passed'] is True and interpreter['boot_id'] == parent['boot_id']
            and ap['interpreter'] == interpreter['path']
            and str(Path(ap['interpreter']).resolve()) == interpreter['realpath']
            and [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == interpreter['stat'],
            'Retained original interpreter identity')
    require(reader.linked(ap['limits_link'])['limits'] == LIMITS, 'Root bounded cost link')
    lease = reader.linked(ap['lease_authority'])
    require(lease['passed'] is True and lease['boot_id'] == parent['boot_id']
            and lease['gpu_uuid'] == UUID and lease['physical_gpu'] == 0 and lease['cpu'] == ap['cpu']
            and lease['worker_cgroup'] == parent['cgroup'] and lease['expires_unix'] >= time.time()+180,
            'Root fresh delegated queue/lease/cgroup evidence')
    create_output(ap, output)
    terminal = {'schema': 'grpo31_original_weight_controller_terminal_v1', 'passed': False,
                'ap_sha256': args.ap_sha256, 'parent_identity': parent, 'reader_bytes': reader.total,
                'worker_exit_code': None, 'owned_group_closed': False, 'actual_GPU_semantics_passed': False,
                'whole_cycle_qualified': False}
    process = None
    began = time.monotonic()
    old_signals = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        permit = make_permit(ap, parent, time.time(), output)
        permit_path = output / 'worker-permit.json'
        digest = write(permit_path, permit)
        process = subprocess.Popen([ap['interpreter'], str(WORKER), '--execute', '--permit', str(permit_path),
                    '--permit-sha256', digest, '--output', permit['output']], start_new_session=True,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ,
                    'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                    'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1'})
        child = identity(process.pid)
        terminal['child_identity'] = child
        require(child['cgroup'] == parent['cgroup'] and os.getpgid(process.pid) == process.pid,
                'Child inherited exact cgroup and owns its fresh process group')
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        count = 0
        with (output / 'worker.log').open('xb') as log:
            while selector.get_map():
                require(time.monotonic()-began < 170, 'Controller170s timeout')
                for key, _ in selector.select(.2):
                    data = os.read(key.fileobj.fileno(), 65536)
                    if not data:
                        selector.unregister(key.fileobj)
                    else:
                        require(count+len(data) <= LIMITS['log_bytes'], 'Worker log cap exceeded')
                        log.write(data)
                        count += len(data)
        selector.close()
        terminal['worker_exit_code'] = process.wait(timeout=max(.1, 170-(time.monotonic()-began)))
        result_raw = reader.read(output / 'result.json')
        result = json.loads(result_raw)
        terminal.update(result_sha256=hashlib.sha256(result_raw).hexdigest(),
                        actual_GPU_semantics_passed=result.get('passed') is True and result.get('actual_native_marlin') is True
                        and result.get('actual_checkpoint_inverse_qualified') is True
                        and result.get('schema') == 'grpo31_original_weight_operation_result_v1',
                        worker_exit_code=process.returncode)
        require(process.returncode == 0 and terminal['actual_GPU_semantics_passed'], 'Native numerical worker did not pass')
        terminal['passed'] = True
    except Exception as error:
        terminal.update(passed=False, error_type=type(error).__name__, error=str(error))
    finally:
        for sig in old_signals:
            signal.signal(sig, signal.SIG_IGN)
        if process is not None:
            terminal['owned_group_closed'] = drain_group(process)
            terminal['worker_exit_code'] = process.poll()
        terminal['passed'] = terminal['passed'] and terminal['owned_group_closed']
        terminal['elapsed_seconds'] = time.monotonic()-began
        terminal['output_bytes_before_terminal'] = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
        if terminal['output_bytes_before_terminal'] + 128*2**10 > LIMITS['output_bytes']:
            terminal.update(passed=False, output_cap_failed=True)
        write(output / 'terminal.json', terminal)
        for sig, handler in old_signals.items():
            signal.signal(sig, handler)
    return 0 if terminal['passed'] else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--ap')
    parser.add_argument('--ap-sha256')
    parser.add_argument('--output')
    args = parser.parse_args()
    if not args.execute:
        require(not any((args.ap, args.ap_sha256, args.output)), 'Execution args require execute')
        print('DEFAULT_OFF: root delegation required; no permit, queue or GPU actions')
        return 0
    require(all((args.ap, args.ap_sha256, args.output)), 'Root AP/hash/output required')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
