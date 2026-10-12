"""Default-off proof of queue ingress using seven temporary real flock locks."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
CONTROLLER = HERE / 'baseline32k-unsloth-E2B-GRPO32K-sharded-controller-v1.py'
CONTROLLER_SHA = 'ccd46bf8c745ea11d480b420d2f8d158a5a30f9755ea3cca2348d58d0951219c'
OUTPUT = HERE / 'baseline32k-unsloth-E2B-GRPO32K-sharded-controller-ingress-CPUproof-v1.json'


def run():
    started = time.monotonic()
    raw = CONTROLLER.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == CONTROLLER_SHA
    assert not OUTPUT.exists()
    spec = importlib.util.spec_from_file_location('_temporary_sharded_ingress_review', CONTROLLER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = {key: getattr(module, key) for key in ('ROOT', 'HERE', 'AP')}
    rows, fds, paths = [], [], []
    metadata = {}
    try:
        with tempfile.TemporaryDirectory(prefix='gemma-ingress-CPUproof-') as temporary:
            root = Path(temporary)
            module.ROOT = root
            module.HERE = root / 'research'
            module.HERE.mkdir()
            module.AP = module.HERE / 'TEMPORARY_NOT_AUTHORITY.json'
            module.AP.write_text('{"temporary_CPU_fixture_not_authority":true}\n')
            job = root / 'jobs' / module.OWNER
            worker = job / 'worker'
            worker.mkdir(parents=True)
            uuids = ['GPU-CPU-PROOF-' + str(i) for i in range(6)]
            plan = {'queue_label': module.OWNER, 'GPU_UUIDs': uuids}
            lab = root / 'grpo_workstation_lab/orchestration'
            (lab / 'gpu-leases').mkdir(parents=True)
            paths = [lab / 'lease.lock', *[lab / 'gpu-leases' / (u + '.lock') for u in sorted(uuids)]]
            for path in paths:
                fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fds.append(fd)
            sources = {str(module.AP): hashlib.sha256(module.AP.read_bytes()).hexdigest(),
                       str(CONTROLLER): CONTROLLER_SHA}
            baseline = dict(gpus=list(range(6)), timeout_seconds=1000, kind='diagnostic',
                            cpu_threads=4, source_sha256=sources)

            def write_case(change_job=None, change_launch=None):
                queued = copy.deepcopy(baseline)
                if change_job:
                    change_job(queued)
                raw_job = json.dumps(queued, sort_keys=True).encode()
                (job / 'job.json').write_bytes(raw_job)
                launch = dict(pid=os.getpid(), job_sha256=hashlib.sha256(raw_job).hexdigest(),
                              source_sha256=copy.deepcopy(queued['source_sha256']), uuids=uuids[:])
                if change_launch:
                    change_launch(launch)
                (job / 'launch.json').write_text(json.dumps(launch))

            def accept(name):
                write_case()
                value = module.queue_ingress(worker, copy.deepcopy(plan))
                assert value['all7_locks_held'] is True
                assert value['actual_launch_pid'] == os.getpid()
                assert value['inherited_lease_FDs'] == {str(p): fd for p, fd in zip(paths, fds)}
                rows.append(dict(case=name, accepted=True, inherited_FD_count=7))

            def reject(name, change_job=None, change_launch=None, changed_plan=None):
                write_case(change_job, change_launch)
                try:
                    module.queue_ingress(worker, changed_plan or copy.deepcopy(plan))
                except (AssertionError, ValueError, KeyError) as error:
                    rows.append(dict(case=name, accepted=False, exception=type(error).__name__))
                else:
                    raise AssertionError('Invalid ingress accepted: ' + name)

            accept('joined_real_PID_AP_source_UUID_diagnostic_CPU4_all6_queue1000')
            reject('wrong_launch_PID', change_launch=lambda x: x.update(pid=os.getpid()+1))
            reject('wrong_job_digest', change_launch=lambda x: x.update(job_sha256='0'*64))
            reject('wrong_launch_UUID_order', change_launch=lambda x: x.update(uuids=uuids[::-1]))
            reject('wrong_plan_UUIDs', changed_plan=dict(plan, GPU_UUIDs=uuids[:-1]+['GPU-CPU-PROOF-other']))
            reject('wrong_job_GPU_indices', change_job=lambda x: x.update(gpus=[0, 1, 2, 3, 4]))
            reject('wrong_kind', change_job=lambda x: x.update(kind='performance'))
            reject('wrong_timeout_lower', change_job=lambda x: x.update(timeout_seconds=999))
            reject('wrong_timeout_higher', change_job=lambda x: x.update(timeout_seconds=1001))
            reject('wrong_CPU_threads', change_job=lambda x: x.update(cpu_threads=3))
            reject('wrong_AP_digest', change_job=lambda x: x['source_sha256'].update({str(module.AP): '0'*64}))
            reject('missing_AP_source_pin', change_job=lambda x: x['source_sha256'].pop(str(module.AP)))
            reject('launch_source_map_mismatch', change_launch=lambda x: x['source_sha256'].update({str(CONTROLLER): '0'*64}))
            reject('wrong_queue_label', changed_plan=dict(plan, queue_label='another-job'))
            # Closing a real temporary FD removes both inheritance evidence and its lock.
            missing = 3
            os.close(fds[missing])
            fds[missing] = None
            reject('missing_inherited_GPU_reservation_FD')
            fds[missing] = os.open(paths[missing], os.O_RDWR | os.O_CLOEXEC)
            fcntl.flock(fds[missing], fcntl.LOCK_EX | fcntl.LOCK_NB)
            # An open FD alone is insufficient: the original ingress must observe its lock.
            fcntl.flock(fds[0], fcntl.LOCK_UN)
            reject('inherited_FD_without_held_global_reservation')
            fcntl.flock(fds[0], fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fds[-1], fcntl.LOCK_UN)
            reject('inherited_FD_without_held_GPU_reservation')
            fcntl.flock(fds[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
            accept('all_reservations_restored_after_negative_cases')
            metadata = dict(real_temporary_flock_FDs=len(fds), actual_proof_PID=os.getpid(),
                            isolated_ROOT=str(root), temporary_tree_not_real_lab=True,
                            actual_function=module.queue_ingress.__qualname__,
                            actual_function_source_file=module.queue_ingress.__code__.co_filename)
            for fd in fds:
                os.close(fd)
            fds.clear()
            for path in paths:
                with path.open('r') as probe:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            rows.append(dict(case='all_seven_temporary_locks_released', passed=True))
        assert not root.exists()
    finally:
        for fd in fds:
            if fd is not None:
                os.close(fd)
        for key, value in original.items():
            setattr(module, key, value)
    assert all(getattr(module, key) == value for key, value in original.items())
    assert not any(name == 'torch' or name.startswith(('torch.', 'pynvml', 'unsloth', 'triton')) for name in sys.modules)
    result = dict(schema='baseline32k_unsloth_E2B_GRPO32K_sharded_controller_ingress_CPUproof_v1',
                  passed=True, created_UTC=datetime.now(timezone.utc).isoformat(),
                  seconds=time.monotonic()-started, checks=len(rows), cases=rows, temporary_metadata=metadata,
                  source=dict(path=str(CONTROLLER), bytes=len(raw), sha256=CONTROLLER_SHA),
                  proof_source=dict(path=str(Path(__file__).resolve()),
                                    sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                  module_globals_restored=True, temporary_tree_removed=True,
                  real_lab_locks_or_authority_touched=False, controller_run_calls=0,
                  Docker_NVML_framework_GPU_calls=0, root_AP_manifest_queue_changes=0,
                  scope='Actual pinned queue_ingress executed with isolated temporary metadata and seven real temporary flock descriptors. CPU ingress proof only; no runtime, source-closure, GPU, quality or admission claim.')
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True, checks=len(rows), seconds=result['seconds'],
                          receipt=str(OUTPUT), sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    if parser.parse_args().run:
        run()
    else:
        print('{"default_off":true,"temporary_lock_metadata_calls":0,"GPU_calls":0}')
