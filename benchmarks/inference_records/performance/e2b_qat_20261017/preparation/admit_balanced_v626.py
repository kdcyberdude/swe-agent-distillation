"""Verify current ownership and immutable inputs before enqueueing the allocation screen."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[5]
PREP=Path(__file__).parent/'native_MTP2_balanced144_112_fd_v622'
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
import gpu_queue as queue


if __name__=='__main__':
    job=json.loads((PREP/'job.json').read_text())
    for name in ('job.json','closure_job_v624.json','failure_job_v625.json'):
        queue.validate(json.loads((PREP/name).read_text()))
    status=json.loads(subprocess.check_output([sys.executable,
        str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status'],text=True))
    live=queue.sample(queue.LAB)
    assert not status['paused'] and not status['sensing_error'] and not status['orphaned_jobs']
    assert status['budgets']['cpu_threads']>=job['cpu_threads']
    assert status['budgets']['max_ram_gib']>=job['max_ram_gib']
    names=subprocess.check_output(['nvidia-smi','--id=0,1,2,3,4,5',
        '--query-gpu=index,uuid,name,memory.total','--format=csv,noheader,nounits'],text=True)
    observed=[]
    for line in names.splitlines():
        index,uuid,name,memory=[value.strip() for value in line.split(',')]
        rank=int(index)
        assert uuid==queue.UUIDS[rank]
        assert ('RTX 5090' in name)==(rank in (0,1,5))
        observed.append(dict(index=rank,uuid=uuid,name=name,memory_MiB=int(memory)))
    probes=[]
    try:
        for port in range(22440,22446):
            probe=socket.socket();probe.bind(('127.0.0.1',port));probes.append(probe)
    finally:
        for probe in probes:probe.close()
    spec=json.loads((PREP/'run_spec.json').read_text())
    free=shutil.disk_usage(Path(spec['prepared'])).free
    assert free>=64*2**30
    try:
        with queue.reservation(queue.LAB,range(6)):available=True
    except BlockingIOError:available=False
    containers=subprocess.check_output(['docker','ps','--no-trunc','--format','{{json .}}'],text=True)
    proof=dict(utc=queue.utc(),GPU_source_pins_verified=len(job['source_sha256']),
        status=status,live=live,target_hardware=observed,lease_available_now=available,
        CPU_affinity=sorted(os.sched_getaffinity(0)),load_average=os.getloadavg(),
        meminfo=Path('/proc/meminfo').read_text(),free_disk_bytes=free,ports=list(range(22440,22446)),
        Docker_containers=[json.loads(line) for line in containers.splitlines()],
        scope='Read-only sensing plus immediate lease check, no owned card reclaimed. '
              'Queue controls admission/rechecks all sources and exact UUID leases; any existing owner takes precedence. GPU6 excluded.')
    with (PREP/'admission_v626.json').open('x') as stream:stream.write(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(passed=True,source_pins=proof['GPU_source_pins_verified'],
        lease_available_now=available,free_disk_GiB=free/2**30,GPU_enqueued=False)))
