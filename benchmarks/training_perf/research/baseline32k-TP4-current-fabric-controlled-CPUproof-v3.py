"""CPU-only queued authority and actual seven-descriptor isolation checks."""
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import tempfile
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PARENT = HERE/'baseline32k-TP4-current-fabric-controller-v3.py'
OUT = HERE/'baseline32k-TP4-current-fabric-controlled-CPUproof-v3.json'


def main():
    began = time.monotonic()
    spec = importlib.util.spec_from_file_location('fabric_controlled', PARENT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    original = m.load(HERE/'baseline32k-TP4-current-fabric-controller-v1.py')
    assert m.WORKER == original.WORKER and m.WORKER_SHA == original.WORKER_SHA
    assert m.consumer_command.__code__.co_code == original.consumer_command.__code__.co_code
    assert m.assess_ranks.__code__.co_code == original.assess_ranks.__code__.co_code
    checks = ['Unchanged original four-rank worker, Docker command and rank assessment']
    intent = dict(queued_root_intent=True, reserved_GPUs=m.RESERVED,
        reserved_GPU_UUIDs=m.RESERVED_UUIDS, issued_unix=100., expires_unix=10900.)
    m.root_intent_gate(intent, 100.)
    m.root_intent_gate(intent, 10899.)
    for key, value, now in [('queued_root_intent',False,101.), ('reserved_GPUs',[0,1,2,5],101.),
        ('reserved_GPU_UUIDs',list(reversed(m.RESERVED_UUIDS)),101.), ('issued_unix',102.,101.),
        ('expires_unix',10901.,101.), ('expires_unix',float('nan'),101.),
        ('expires_unix',10900.,10900.)]:
        try:
            m.root_intent_gate({**intent, key:value}, now)
        except AssertionError:
            checks.append('Reject queued intent: '+key+' / '+str(now))
        else:
            raise AssertionError('Invalid queued authority accepted')
    with tempfile.TemporaryDirectory() as temporary, contextlib.ExitStack() as stack:
        root = Path(temporary)
        lab = root/'grpo_workstation_lab/orchestration'
        (lab/'gpu-leases').mkdir(parents=True)
        handles = []
        paths = [(lab/'lease.lock',fcntl.LOCK_SH)] + [
            (lab/'gpu-leases'/(uuid+'.lock'),fcntl.LOCK_EX) for uuid in m.RESERVED_UUIDS]
        for path, lock in paths:
            handle = stack.enter_context(path.open('a+'))
            fcntl.flock(handle.fileno(),lock|fcntl.LOCK_NB)
            handles.append(handle)
        output = root/m.LABEL/'worker'
        output.parent.mkdir()
        admission_path = root/'intent.json'
        admission_path.write_text('{}\n')
        admission = dict(queue_label=m.LABEL, boot_id='CPU_TEST', source_sha256={})
        queued = dict(kind='performance',gpus=m.RESERVED,timeout_seconds=90,
            cpu_threads=4,max_ram_gib=8,source_sha256={str(admission_path):m.sha(admission_path)})
        launch = dict(pid=os.getpid(),uuids=m.RESERVED_UUIDS,boot_id='CPU_TEST',cores=[8,9,10,11],
            source_sha256=queued['source_sha256'])
        def write_queue():
            raw=(json.dumps(queued)+'\n').encode()
            (output.parent/'job.json').write_bytes(raw)
            launch['job_sha256']=hashlib.sha256(raw).hexdigest()
            (output.parent/'launch.json').write_text(json.dumps(launch)+'\n')
        write_queue()
        with patch.object(m,'ROOT',root), patch.object(m.os,'sched_getaffinity',lambda pid:{8,9,10,11}), \
            patch.dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(m.RESERVED_UUIDS)):
            result=m.queue_and_lease_gate(output,admission,admission_path)
            assert len(result['owned_lease_FDs']) == 7
            checks.append('Complete actual gate with seven real own FLOCK descriptors')
            fcntl.flock(handles[-2].fileno(),fcntl.LOCK_UN)
            try:
                m.queue_and_lease_gate(output,admission,admission_path)
            except AssertionError:
                checks.append('Reject unheld reserved GPU4 descriptor, although outside consumer group')
            else:
                raise AssertionError('Missing sixth-card isolation accepted')
            fcntl.flock(handles[-2].fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            for key,value in [('kind','diagnostic'),('gpus',[0,1,2,5]),('timeout_seconds',91)]:
                prior=queued[key];queued[key]=value;write_queue()
                try:
                    m.queue_and_lease_gate(output,admission,admission_path)
                except AssertionError:
                    checks.append('Reject queue '+key)
                else:
                    raise AssertionError('Incorrect reservation accepted')
                queued[key]=prior;write_queue()
    return dict(schema='baseline32k_TP4_current_fabric_controlled_CPUproof_v3',
        passed=True,checks=checks,controller_sha256=m.sha(PARENT),
        original_controller_sha256=m.sha(HERE/'baseline32k-TP4-current-fabric-controller-v1.py'),
        worker_sha256=m.WORKER_SHA,actual_GPU_calls=0,actual_Docker_calls=0,
        reused_worker_math_proof=str(HERE/'baseline32k-TP4-current-fabric-CPUproof-v1.json'),
        reused_controller_proof=str(HERE/'baseline32k-TP4-current-fabric-controller-CPUproof-v1.json'),
        seconds=time.monotonic()-began,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scope='CPU source and authority checks only; actual runtime/transport/latency remain held')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
    result=main()
    assert not OUT.exists()
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],checks=len(result['checks']),seconds=result['seconds'])))
