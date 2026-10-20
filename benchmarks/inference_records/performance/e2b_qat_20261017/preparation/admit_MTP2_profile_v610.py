"""Read current owners and verify all prepared profile inputs before queue admission."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_MTP2_graphnode_nsys5_fd_v608'
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
import gpu_queue as queue


if __name__ == '__main__':
    manifest = json.loads((PREP/'job.json').read_text())
    spec = json.loads((PREP/'run_spec.json').read_text())
    queue.validate(manifest)
    status = json.loads(subprocess.check_output([sys.executable,
        str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status'],text=True))
    live = queue.sample(queue.LAB)
    assert not live['active_lab_jobs']
    assert not status['running'] and not status['pending'] and not status['orphaned_jobs']
    assert not status['paused'] and not status['sensing_error']
    assert all(value['reason']=='free' for value in status['gpus'].values())
    assert all(owner['type']=='G' for value in live['gpus'].values() for owner in value['owners'])
    assert set(manifest['gpus']) == set(range(6))
    assert [live['gpus'][i]['uuid'] for i in range(6)] == queue.UUIDS
    with queue.reservation(queue.LAB,range(6)):
        lease_available = True
    probes = []
    try:
        for port in range(22434,22440):
            probe=socket.socket();probe.bind(('127.0.0.1',port));probes.append(probe)
    finally:
        for probe in probes:probe.close()
    free = shutil.disk_usage(Path(spec['prepared'])).free
    assert free >= 64*2**30
    assert status['budgets']['cpu_threads'] >= manifest['cpu_threads']
    assert status['budgets']['max_ram_gib'] >= manifest['max_ram_gib']
    containers = subprocess.check_output(['docker','ps','--no-trunc','--format','{{json .}}'],text=True)
    for version,label in [('v598','adk-e2b-qat-current-best-node-closure-CPU-20261020-v598'),
                          ('v599','adk-e2b-qat-current-best-node-failure-CPU-20261020-v599')]:
        target=BASE/'preparation/native_current_graphnode_nsys5_fd_v597'/f'CPU_terminal_{version}'
        target.mkdir()
        source=queue.DEFAULT_QUEUE/'jobs'/label
        for name in ('receipt.json','log.txt'):
            shutil.copyfile(source/name,target/name)
    proof=dict(utc=queue.utc(),source_pins_verified=len(manifest['source_sha256']),
        status=status,live=live,lease_available=lease_available,ports=list(range(22434,22440)),
        available_CPU_affinity=sorted(os.sched_getaffinity(0)),load_average=os.getloadavg(),
        meminfo=Path('/proc/meminfo').read_text(),free_disk_bytes=free,
        Docker_containers=[json.loads(line) for line in containers.splitlines()],
        scope='Read-only admission plus immediate lease availability check; no owner disturbed. '
              'Queue rechecks ownership, source pins, CPU/RAM and exact UUID leases at actual launch. GPU6 excluded.')
    with (PREP/'admission_v610.json').open('x') as stream:
        stream.write(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(admission_passed=True,source_pins=proof['source_pins_verified'],
        free_disk_GiB=free/2**30,GPU_enqueued=False)))
