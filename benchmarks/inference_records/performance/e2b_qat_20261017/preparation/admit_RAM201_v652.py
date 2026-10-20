"""Check fresh shared resources and admit the checkpointed memory-only screen."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'


def read(path):
    return json.loads(path.read_text())


if __name__=='__main__':
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'));import gpu_queue as queue
    job=read(PREP/'job.json');spec=read(PREP/'run_spec.json')
    config=read(Path(spec['prepared'])/'run-config.json');headroom=read(PREP/'headroom_derivation_v649.json')
    assert (job['cpu_threads'],job['max_ram_gib'],config['memory_gib'])==(26,208,201)
    assert job['gpus']==list(range(6)) and config['port']==22542
    assert headroom['passed'] and headroom['outside_container_margin_GiB']==7
    assert headroom['remaining_after_scaled_clients_GiB']>1.5
    state=Path(config['compaction_state_dir'])/'state.json'
    with state.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()=='6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    checkpoint=subprocess.check_output(['git','log','-1','--format=%H','--',str(PREP/'job.json')],text=True).strip()
    assert checkpoint and subprocess.check_output(['git','show',checkpoint+':'+str((PREP/'job.json').relative_to(ROOT))])==(PREP/'job.json').read_bytes()
    status=read(queue.DEFAULT_QUEUE/'status.json');live=queue.sample(queue.LAB)
    containers=subprocess.check_output(['docker','ps','--format','{{json .}}'],text=True,timeout=15)
    probes=[]
    try:
        for port in range(22542,22548):
            probe=socket.socket();probe.bind(('127.0.0.1',port));probes.append(probe)
    finally:
        for probe in probes:probe.close()
    assert shutil.disk_usage('/alex/gemma_swe_artifacts').free>=64*2**30
    report=dict(utc=datetime.now(timezone.utc).isoformat(),queue=status,actual_owners_and_lab=live,
        CPU_affinity=sorted(os.sched_getaffinity(0)),load=os.getloadavg(),
        memory=[line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','MemTotal:'))],
        artifact_free_bytes=shutil.disk_usage('/alex/gemma_swe_artifacts').free,
        Docker_containers=[json.loads(line) for line in containers.splitlines()],ports_probed=list(range(22542,22548)),
        source_checkpoint=checkpoint,headroom=headroom,scope='Fresh admission check; dispatcher '
            'retains FIFO, memory admission and exclusive UUID leases and rechecks owners at '
            'actual launch. PhysicalGPU6 excluded; no queue/global budget expansion.')
    with (PREP/'admission_resources_v652.json').open('x') as stream:stream.write(json.dumps(report,indent=2)+'\n')
    registered=queue.enqueue(queue.DEFAULT_QUEUE,job)
    with (PREP/'registration_v652.json').open('x') as stream:stream.write(json.dumps(dict(
        registered=str(registered),label=job['label'],source_checkpoint=checkpoint,
        positive_closure_prepared=True,failure_retention_prepared=True,automatic_successor=False),indent=2)+'\n')
    print(json.dumps(dict(registered=str(registered),source_checkpoint=checkpoint)))
