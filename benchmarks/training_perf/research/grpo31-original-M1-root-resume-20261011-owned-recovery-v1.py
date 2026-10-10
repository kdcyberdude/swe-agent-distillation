"""Escalate only the verified failed owned invocation, then original cleanup."""
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import time
from types import ModuleType

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
H=ROOT/'benchmarks/training_perf/research'
OUT=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M1CAP11D'
P='grpo31-original-M1-root-resume-20261011-'


def main():
    assert os.sched_getaffinity(0)=={47}
    assert callable(os.pidfd_open) and callable(signal.pidfd_send_signal)
    start=time.perf_counter()
    cost=dict(decision='Escalate exact owned failed invocation after original SIGTERM/90s terminal wait failed; restore original terminal lease cleanup',
        root_authorized=True,CPU47=True,wall_seconds=30,model_framework_GPU_reads=0,unknown_owner_signals=0)
    with (H/(P+'owned-recovery-cost-v1.json')).open('x') as f:json.dump(cost,f,indent=2);f.write('\n')
    failure=json.loads((OUT/'startup-parent-failure-v1.json').read_bytes());owner=failure['owner']
    assert failure['error']=="URLError(ConnectionRefusedError(111, 'Connection refused'))" and failure['terminal_cleanup_verified'] is False
    receipt=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_original_first_ACTING_M1_capture_resume_20261011_gpu0_v1/receipt.json').read_bytes())
    assert receipt['exit_code']==1 and receipt['timed_out'] is False
    path=H/'grpo31-original-M1-runtime-next-resume-20261011-parent-v1.py';raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='9a508141ec2eaa36871a400a90c9ce2407c574e59f86c7bca862a9600e52cae9'
    parent=ModuleType('_root_original_failed_M1_parent');parent.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(parent));own=parent.ownership();ops=own.Ops()
    lab=ROOT/'grpo_workstation_lab/orchestration';uuid='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
    with (lab/'lease.lock').open('a+') as lock,(lab/'gpu-leases'/(uuid+'.lock')).open('a+') as gpu:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fresh=own.identity(ops,owner['unit'],owner['allowed_cmdlines'],invocation=owner['invocation_id'])
        assert all(fresh[k]==owner[k] for k in ('main_pid','main_start_ticks','invocation_id','control_group'))
        fd=os.pidfd_open(owner['main_pid'])
        try:
            assert ops.start_ticks(owner['main_pid'])==owner['main_start_ticks']
            assert own.identity(ops,owner['unit'],owner['allowed_cmdlines'],invocation=owner['invocation_id'])==fresh
            signal.pidfd_send_signal(fd,signal.SIGKILL)
        finally:os.close(fd)
        deadline=time.monotonic()+15
        while True:
            try:terminal=own.terminal_owned(ops,owner);break
            except RuntimeError:
                assert time.monotonic()<deadline;time.sleep(.1)
        lease=ModuleType('_root_original_failed_M1_lease');lease.__file__=str(parent.LEASE)
        exec(compile(parent.lease_tree(),str(parent.LEASE),'exec'),vars(lease))
        class BorrowedLock:
            def open(self,mode):
                assert mode=='a+'
                return os.fdopen(os.dup(lock.fileno()),mode)
        lease.LOCK=BorrowedLock()
        parent.cleanup_function(lease,own,ops)(owner,OUT)
        result=dict(passed=True,exact_owner=fresh,pidfd_SIGKILL_after_failed_original_SIGTERM=True,
            terminal=terminal,original_cleanup_and_lease_reconciliation_verified=True,
            unknown_owners_signaled=False,wall_seconds=time.perf_counter()-start)
        with (H/(P+'owned-recovery-result-v1.json')).open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
