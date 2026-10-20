"""Admit only the two checkpointed operation probes through the shared queue."""
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=HERE/'global_attention_M32_W8_v628'


if __name__=='__main__':
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    import gpu_queue as queue
    checkpoint=json.loads((PREP/'checkpoint_v635.json').read_text())
    assert checkpoint['passed']
    status=json.loads((queue.DEFAULT_QUEUE/'status.json').read_text())
    live=queue.sample(queue.LAB)
    containers=subprocess.run(['docker','ps','--format','{{json .}}'],capture_output=True,text=True,
                              check=True,timeout=15).stdout
    resource=dict(utc=datetime.now(timezone.utc).isoformat(),queue=status,actual_owners_and_lab=live,
        available_affinity=sorted(os.sched_getaffinity(0)),load=os.getloadavg(),
        memory=[line for line in Path('/proc/meminfo').read_text().splitlines()
                if line.startswith(('MemAvailable:','MemTotal:'))],
        artifact_free_bytes=shutil.disk_usage('/alex/gemma_swe_artifacts').free,
        Docker_containers=[json.loads(line) for line in containers.splitlines()],
        TCP_ports_requested=[],checkpoint=checkpoint,
        scope='Fresh ownership/lease/CPU/RAM/disk/container check. Shared queue rechecks leases at '
              'actual launch; no low-utilization owner is treated as free. PhysicalGPU6 excluded.')
    assert resource['artifact_free_bytes']>=24*2**30
    with (PREP/'GPU_admission_resources_v636.json').open('x') as stream:
        stream.write(json.dumps(resource,indent=2)+'\n')
    helper_spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(helper_spec);helper_spec.loader.exec_module(helper)
    proof=helper.derive(HERE/'global_attention_M16_K16_v502_cache/close_operations.py',
        PREP/'close_operations.py',[
            ('inference_adk_qat_global_small_closure','inference_adk_qat_global_w8_closure'),
            ('runs_global_small_','runs_global_w8_'),('_v502_cache','_v634'),
            ('SMALL16','WARP8'),('e2b-small-output-readback','e2b-w8-output-readback')])
    helper.write(PREP/'operation_retention_derivation_v636.json',dict(passed=True,derivation=proof))
    for arch in ('sm120','sm89'):
        manifest=json.loads((PREP/(arch+'_job.json')).read_text())
        assert all(queue.sha(path)==digest for path,digest in manifest['source_sha256'].items())
        registered=queue.enqueue(queue.DEFAULT_QUEUE,manifest)
        report=dict(architecture=arch,registered=str(registered),label=manifest['label'],
                    source_checkpoint=checkpoint['commit'],independent_CPU_closure_prepared=True,
                    automatic_successor=False)
        helper.write(PREP/(arch+'_GPU_enqueue_v636.json'),report)
        print(json.dumps(report),flush=True)
