"""Admit the one predeclared native A/A and MTP2 full-corpus pair after CPU gates."""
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


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'));import gpu_queue as queue
    cpu=queue.DEFAULT_QUEUE/'jobs/adk-e2b-qat-quality-APC-observer-CPU-20261020-v703'
    receipt=read(cpu/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
    assert not receipt.get('resource_violation')
    assert read(cpu/'worker/completion.json')['passed'] and read(cpu/'worker/completion.json')['tests']==3
    cpu_manifest=read(cpu/'job.json')
    assert all(sha(path)==sha(cpu/'sources'/digest)==digest for path,digest in cpu_manifest['source_sha256'].items())
    inputs=read(HERE/'frozen_quality_inputs_v697/verified_paths.json')
    assert inputs['passed'] and inputs['cohort_unchanged']
    assert all(sha(row['path'])==row['sha256'] for row in inputs['datasets'].values())
    folders=[HERE/'quality_native_AA_v693',HERE/'quality_MTP2_native_control_v692']
    prepared=[]
    for folder,port in zip(folders,(22566,22560),strict=True):
        job=read(folder/'job.json');spec=read(folder/'run_spec.json');config=read(Path(spec['prepared'])/'run-config.json')
        queue.validate(job);queue.validate(read(folder/'audit_job_v705.json'))
        assert (job['gpus'],job['cpu_threads'],job['max_ram_gib'],job['timeout_seconds'])==(list(range(6)),26,208,1800)
        assert config['port']==port and config['memory_gib']<=200 and config['cpu_threads']<=26
        assert not (queue.DEFAULT_QUEUE/'jobs'/job['label']).exists(),'Preserve the original one-run-per-role protocol'
        assert all(sha(Path(spec['prepared'])/name)==digest for name,digest in spec['prepared_sources_sha256'].items())
        checkpoint=subprocess.check_output(['git','log','-1','--format=%H','--',str(folder/'job.json')],text=True).strip()
        assert subprocess.check_output(['git','show',checkpoint+':'+str((folder/'job.json').relative_to(ROOT))])==(folder/'job.json').read_bytes()
        for image in (spec['image_id'],spec['quality']['docker_image']):
            assert subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',image],text=True,timeout=10).strip()==image
        prepared.append((folder,job,checkpoint,config))
    status=read(queue.DEFAULT_QUEUE/'status.json');live=queue.sample(queue.LAB)
    containers=subprocess.check_output(['docker','ps','--format','{{json .}}'],text=True,timeout=15)
    probes=[]
    try:
        for port in range(22560,22572):
            probe=socket.socket();probe.bind(('127.0.0.1',port));probes.append(probe)
    finally:
        for probe in probes:probe.close()
    assert shutil.disk_usage('/alex/gemma_swe_artifacts').free>=64*2**30
    report=dict(utc=datetime.now(timezone.utc).isoformat(),queue=status,actual_owners_and_lab=live,
        CPU_affinity=sorted(os.sched_getaffinity(0)),load=os.getloadavg(),
        memory=[line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','MemTotal:'))],
        artifact_free_bytes=shutil.disk_usage('/alex/gemma_swe_artifacts').free,
        Docker_containers=[json.loads(line) for line in containers.splitlines()],ports_probed=list(range(22560,22572)),
        CPU_observer_receipt_sha256=sha(cpu/'receipt.json'),frozen_input_binding=inputs,
        source_checkpoints={job['label']:checkpoint for folder,job,checkpoint,config in prepared},
        scope='One original-native A/A diagnostic then one current-best MTP2 candidate, all1501original '
            'items, original reference and declared v2score/numerical gates. Dispatcher retains FIFO/SFT '
            'priority, all-six UUID leases and actual resource admission; physicalGPU6 excluded. No '
            'repeated-until-pass generation, reference replacement, automatic successor or promotion.')
    for folder,job,checkpoint,config in prepared:
        with (folder/'admission_resources_v707.json').open('x') as stream:stream.write(json.dumps(report,indent=2)+'\n')
        registered=queue.enqueue(queue.DEFAULT_QUEUE,job)
        with (folder/'registration_v707.json').open('x') as stream:stream.write(json.dumps(dict(
            registered=str(registered),source_checkpoint=checkpoint,CPU_observer_gate_passed=True,
            original_reference_unchanged=True,independent_closure_prepared=True,automatic_successor=False),indent=2)+'\n')
        print(json.dumps(dict(registered=str(registered),source_checkpoint=checkpoint)))
