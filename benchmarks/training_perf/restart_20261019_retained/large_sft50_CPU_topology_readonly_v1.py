"""Resolve physical CPU topology of the existing trainer/collector allocation."""
from datetime import datetime,timezone
import hashlib,json,subprocess
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
basic=json.loads(subprocess.check_output(['lscpu','--json'],text=True))
extended=json.loads(subprocess.check_output(['lscpu','--json','--extended=CPU,CORE,SOCKET,NODE,MAXMHZ,ONLINE'],text=True))
rows={row['cpu']:row for row in extended['cpus']};assert len(rows)==48
path=Q/'large-sft50-async-sustained-seed7-20261020-v1/launch.json';launch=json.loads(path.read_text());cores=launch['cores'];assert len(cores)==26
controller=H/'large_sft_run.py';source=controller.read_text();assert 'trainer_cores, collector_cores = cores[:24], cores[24:]' in source
trainer,collectors=cores[:24],cores[24:]
def physical(indices):return {(rows[index]['socket'],rows[index]['core']) for index in indices}
assert len(physical(trainer))==24 and len(physical(collectors))==2 and physical(collectors)<=physical(trainer)
report=dict(schema='large_sft_CPU_topology_readonly_v1',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),
    lscpu=basic,extended=extended,failed_sustained_launch=ref(path),original_controller=ref(controller),
    trainer_logical_CPUs=trainer,collector_logical_CPUs=collectors,trainer_physical_cores=sorted(physical(trainer)),
    collector_physical_cores=sorted(physical(collectors)),collector_cores_shared_with_trainer=sorted(physical(trainer)&physical(collectors)),
    CPU_affinity_modified=False,new_GPU_experiment_admitted=False,causal_slowdown_proven=False,MFU_qualified=False,
    scope='Read-only24physical-core/48SMTThreadripperhosttopologyandactual26-logicalCPUlaunch. Trainer0-23includesall24physicalcores;collectors24/25areSMTsiblingsoftrainer0/1. Thisdoesnotprovecontentionorsaving. SavedCPUincalltimesincludeGPUwaits;usethependingkernel/runtime/copytracebeforeadmittinganyaffinitytest. KeeporiginalFIFO,CPUbudgets,countersandtrainingunchanged.')
path=A/'CPU_topology_readonly_inspection_v1.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(inspection=ref(path),trainer_physical_cores=len(physical(trainer)),collector_shared_physical_cores=sorted(physical(collectors)),affinity_modified=False)))
