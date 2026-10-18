"""CPU-only preparation of the bounded native Marlin resource experiment."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import struct
import subprocess
import sys
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'benchmarks/results/training_perf/large_sft_mfu40_20261015'


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def identity(old):
    path=Path(old['path']);before=path.stat()
    signature=lambda s:[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
    assert signature(before)[1:]==old['stat'][1:] and before.st_size==old['bytes'],'Checkpoint inode/size/mtime changed'
    with path.open('rb') as file:
        n=struct.unpack('<Q',file.read(8))[0];assert 0<n<=2**20;header=file.read(n)
    assert len(header)==n and hashlib.sha256(header).hexdigest()==old['header_sha256'],'Checkpoint header changed'
    assert signature(path.stat())==signature(before),'Checkpoint changed during verification'
    return {**old,'stat':signature(before),'scope':'Current inode/size/mtime/header verified against retained identity; only mount-device numbering may change after reboot. No historical full-weight checksum claim.'}


def prepare():
    options=subprocess.check_output(['findmnt','-n','-o','OPTIONS','-T',str(ART)],text=True).strip().split(',')
    assert 'rw' in options and 'ro' not in options,'Restore writable artifact storage before preparation'
    sys.path.insert(0,str(ROOT))
    from benchmarks.training_perf import gpu_queue,large_sft_marlin_resource_probe as worker
    scripts=ROOT/'benchmarks/training_perf';site=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
    retained=scripts/'large_sft_review_v84_storage_receipt.json'
    old=json.loads(retained.read_text())['actual_checkpoint_identity'];checkpoint=identity(old)
    paths=[Path(__file__),Path(worker.__file__),scripts/'test_large_sft_marlin_resource_probe.py',
        scripts/'large_sft_marlin_resource_readout.py',scripts/'test_large_sft_marlin_resource_readout.py',
        Path(gpu_queue.__file__),retained]
    for name in ('torch/__init__.py','torch/cuda/__init__.py','torch/version.py','vllm/_custom_ops.py',
        'vllm/scalar_type.py','vllm/model_executor/layers/quantization/utils/marlin_utils.py',
        'vllm/_C_stable_libtorch.abi3.so','safetensors/__init__.py','safetensors/torch.py','safetensors/_safetensors_rust.abi3.so','pynvml.py'):
        paths.append(site/name)
    sources={str(path.absolute()):sha(path) for path in paths}
    label='large-sft50-marlin-one-CTA-resource-gpu3-20261018-v1'
    source=ART/'research_sources/large_sft50_prepare_marlin_resource_v1.py'
    policy=ART/'Marlin_one_CTA_resource_prospective_policy_v1.json'
    plan=ART/(label+'.plan.json');manifest=ART/(label+'.manifest.json')
    preflight=ART/'Marlin_one_CTA_resource_preflight_v1.json'
    for path in (source,policy,plan,manifest,preflight):assert not path.exists(),path
    def write(path,value):
        with path.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
    source.write_bytes(Path(__file__).read_bytes())
    write(policy,dict(utc=datetime.now(timezone.utc).isoformat(),
        motivation='Retained GPU3 kernel/grid strata suggest tail-wave contention, but Marlin shapes are mixed and no causality is established. Test native operators at fixed actual checkpoint shapes before any grid/privateABI change.',
        required='All120 native output byte checks; finiteholder windows; diagnostic CUPTI exactlyoneMarlin/oneholder kernel onGPU3,>=95%overlap,128SM/grid128 andregister-basednoncoresidency. Allmeasurements1024row proxies; noNCCL/model/update/SFTcredit.',
        prospective_gate_slowdown_threshold=1.2,trace_excluded_from_timing=True,
        next='Only apositive resource screen justifies furtherSMmargin work. It doesnot establishactualNCCL/modelgain; nofullmodelmemory orqualityadmission.',
        original_checkpoint_identity=old,revalidated_checkpoint_identity=checkpoint,
        runtime_versions={name:importlib.metadata.version(name) for name in ('torch','vllm','safetensors')}))
    sources.update({str(source):sha(source),str(policy):sha(policy)})
    decision='NativepublicMarlin fiveactualQATlayer20projectiongroups with1024rowBF16operationproxies. Balanced12native/finiteoneCTAholder pairs pergroup, exactBF16outputs,finite60Mcycleholder andseparateCUPTIgatewitness. CPUonlysource/identity/resourceadmission beforeGPU. Noarithmeticchange/privateABI/NCCL/modelupdates/SFTcredit. AllGPU0-5exclusive,physical3only/no6,2CPU1math/8GiBhost/6GiBTorchGPU/180worker210queue. Prospective>=1.2gate slowdown+validatedoverlap/noncoresidency only licensesfurtherresearch. AppendFIFO; no181GiBmodelretry.'
    p=dict(physical_gpu=3,layer=20,rows=1024,pairs=12,sleep_cycles=60_000_000,worker_seconds=180,
        GPU_UUIDs=[gpu_queue.UUIDS[i] for i in range(6)],checkpoint_identity=checkpoint,source_sha256=sources,decision=decision)
    worker.validate_plan(p);write(plan,p)
    j=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=1,max_ram_gib=8,timeout_seconds=210,
        environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(i):8192 if i==3 else 2048 for i in range(6)},
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(worker.__file__).resolve()),'--plan',str(plan),'--output','{output}'],
        source_sha256={**sources,str(plan):sha(plan)},decision=decision)
    gpu_queue.validate(j);write(manifest,j)
    write(preflight,dict(utc=datetime.now(timezone.utc).isoformat(),manifest=str(manifest),manifest_sha256=sha(manifest),
        policy_sha256=sha(policy),CPU_only=True,GPU_executed=False,model_optimization_admitted=False))
    return dict(preflight=str(preflight),manifest=str(manifest),manifest_sha256=sha(manifest))


if __name__=='__main__':print(json.dumps(prepare()))
