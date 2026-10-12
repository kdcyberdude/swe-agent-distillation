"""CPU admission checks; real temporary leases, no CUDA or Docker calls."""
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
CONTROLLER = HERE/'baseline32k-large-D512-efficient-attention-operation-controller-v1.py'


def run():
    assert os.sched_getaffinity(0) == {46}
    default = subprocess.check_output([sys.executable, '-B', str(CONTROLLER)], text=True)
    assert json.loads(default) == dict(default_off=True, GPU_Docker_calls=0)
    spec = importlib.util.spec_from_file_location('operation_parent_CPU_only', CONTROLLER)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    checks = ['default_off_no_GPU_Docker_calls']
    with tempfile.TemporaryDirectory(prefix='gemma-D512-operation-CPU-') as directory:
        root = Path(directory)
        parent.ROOT = root
        lab = root/'grpo_workstation_lab/orchestration'
        (lab/'gpu-leases').mkdir(parents=True)
        uuid = 'GPU-1738707b-dfa6-96df-839a-a291d4272011'
        global_lock = (lab/'lease.lock').open('a')
        GPU_lock = (lab/'gpu-leases'/(uuid+'.lock')).open('a')
        fcntl.flock(global_lock, fcntl.LOCK_SH)
        fcntl.flock(GPU_lock, fcntl.LOCK_EX)
        job = root/'baseline32k-large-D512-efficient-attention-operation-GPU5-v1'
        job.mkdir()
        ap = root/'admission.json'
        ap.write_text('{}\n')
        admission = dict(queue_label=job.name, GPU_index=5, GPU_UUID=uuid, boot_id='CPU-test-boot', source_sha256={})
        queued = dict(kind='diagnostic', gpus=[5], timeout_seconds=180, cpu_threads=2, max_ram_gib=8,
                      source_sha256={str(ap): hashlib.sha256(ap.read_bytes()).hexdigest()})

        def invoke(value, changes=None):
            raw = (json.dumps(value, indent=2)+'\n').encode()
            (job/'job.json').write_bytes(raw)
            launch = dict(pid=os.getpid(), job_sha256=hashlib.sha256(raw).hexdigest(), source_sha256=value['source_sha256'],
                          uuids=[uuid], boot_id=admission['boot_id'], cores=[0, 1])
            launch.update(changes or {})
            (job/'launch.json').write_text(json.dumps(launch))
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=uuid), patch.object(parent.os, 'sched_getaffinity', return_value={0, 1}):
                return parent.queue_and_lease_gate(job/'worker', admission, ap)

        actual = invoke(queued)
        assert len(actual['owned_lease_FDs']) == 2 and actual['actual_queue_PID'] == os.getpid()
        checks.append('actual_temporary_SH_and_GPU5_EX_owned_FDs')
        cases = [('kind', 'performance'), ('gpus', [2]), ('timeout_seconds', 181), ('cpu_threads', 3), ('max_ram_gib', 9)]
        for field, value in cases:
            wrong = copy.deepcopy(queued)
            wrong[field] = value
            try:
                invoke(wrong)
            except AssertionError:
                checks.append('reject_wrong_'+field)
            else:
                raise AssertionError(field)
        for changes in [dict(pid=os.getpid()+1), dict(job_sha256='wrong'), dict(uuids=['wrong']), dict(boot_id='wrong'), dict(cores=[0])]:
            try:
                invoke(queued, changes)
            except AssertionError:
                checks.append('reject_wrong_launch_'+next(iter(changes)))
            else:
                raise AssertionError(changes)
        wrong = copy.deepcopy(queued)
        wrong['source_sha256'][str(ap)] = 'wrong'
        try:
            invoke(wrong)
        except AssertionError:
            checks.append('reject_changed_admission_hash')
        else:
            raise AssertionError('Changed admission accepted')
        global_lock.close()
        GPU_lock.close()
    return dict(schema='baseline32k_large_D512_operation_controller_CPUproof_v1', passed=True, CPU_only=True,
                GPU_Docker_calls=0, checks=checks, source_sha256={str(CONTROLLER): hashlib.sha256(CONTROLLER.read_bytes()).hexdigest()},
                reused_current_runtime_bridge_and_own_OFD_implementation=True,
                scope='Parent ingress and default-off checks only; actual GPU numerics and Docker lifecycle remain unmeasured.')


if __name__ == '__main__':
    result = run()
    output = HERE/'baseline32k-large-D512-efficient-attention-operation-controller-CPUproof-v1.json'
    with output.open('x') as file:
        file.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'], checks=len(result['checks']), output=str(output))))
