"""Freeze and optionally admit one native-only 31B batch geometry diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[5];PERF=ROOT/'benchmarks/training_perf';HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(PERF))
from gpu_queue import UUIDS,validate


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def save(path,value):
    text=json.dumps(value,indent=2)+'\n'
    if path.exists():assert path.read_text()==text,'Preserve differing preparation'
    else:path.write_text(text)


def prepare(gpu,admit):
    assert gpu in (2,5)
    base=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018')
    prep=base/f'projection_batch_gpu{gpu}_v1_prepared';prep.mkdir(exist_ok=True)
    bundle=prep/'bundle';bundle.mkdir(exist_ok=True)
    files=['inference_31b_projection_batch.py','inference_adk_qat_attention_probe.py',
        'inference_adk_qat_projection_probe.py','inference_adk_qat_numeric.py']
    for name in files:
        source=PERF/name;target=bundle/name
        if target.exists():assert sha(target)==sha(source)
        else:shutil.copyfile(source,target)
    original=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/31b_full_input_native_capture_closed_audit_v2.json'
    audit=json.loads(original.read_text());inputs=prep/'inputs';inputs.mkdir(exist_ok=True)
    input_hashes={}
    for path,digest in audit['source_sha256'].items():
        if path.endswith('.pt'):
            source=Path(path);assert sha(source)==digest
            target=inputs/source.name
            if target.exists():assert sha(target)==digest
            else:shutil.copyfile(source,target)
            input_hashes[source.name]=digest
    assert len(input_hashes)==6
    model=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct'
    scope=('Native-only operation diagnostic. Six original 31B M1 BF16 activations from the retained '
        'synthetic1024-token diagnostic prompt, repeated identically at M=1,2,6,16,24,32,64,2048,8192. '
        'Original signedINT4/group32/BF16scales, BF16output, nativeMarlinFP32reduce/noatomics. '
        'Every output checked for batch/intrabatch differences and fixed-geometry repeatability. '
        'Same represented inputs/weights CPUFP64 reference with independent math.fsum checks; '
        'old0.01/0.1nativegate failures retained, not relaxed or used to qualify a backend. '
        'Five cache-evicted256MiB operation timings per fixed geometry. '
        'Not independent real requests, a model quality result,32K useful occupancy, or whole-model MFU. '
        'Purpose: locate batch arithmetic before quality-preserving reuse work. '
        'One leased GPU;GPU6 excluded;4CPU/12GiBhost/8GiBGPU/600seconds. No GPU successor.')
    spec=dict(gpu=gpu,gpu_uuid=UUIDS[gpu],bundle=str(bundle),inputs=str(inputs),inputs_sha256=input_hashes,
        model=str(model),model_config_sha256=sha(model/'config.json'),
        weights=[dict(name=p.name,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in sorted(model.glob('*.safetensors'))],
        original_capture_audit=str(original),original_capture_audit_sha256=sha(original),
        work=str(base/f'projection_batch_gpu{gpu}_v1'),container=f'gemma31b-projection-batch-gpu{gpu}-v1',scope=scope,
        source_sha256={str(bundle/name):sha(bundle/name) for name in files})
    spec_path=HERE/f'projection_batch_gpu{gpu}_spec_v1.json';save(spec_path,spec)
    program='import inference_31b_projection_batch as p; from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel; print(p.BATCHES,p.KEYS)'
    cpu=HERE/f'projection_batch_gpu{gpu}_installed_CPU_v1.json'
    if cpu.exists():
        assert json.loads(cpu.read_text())['returncode']==0
    else:
        installed=subprocess.run(['docker','run','--rm','--network','none','--cpus','2','--memory','4g',
            '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','PYTHONPATH=/code',
            '-v',str(bundle)+':/code:ro','--entrypoint','/usr/bin/python3',
            'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399','-c',program],
            capture_output=True,text=True,timeout=60)
        save(cpu,dict(returncode=installed.returncode,stdout=installed.stdout,stderr=installed.stderr))
        assert installed.returncode==0
    sources=[PERF/name for name in files]+[PERF/'test_inference_31b_projection_batch.py',spec_path,original,Path(__file__).resolve(),cpu]
    job=dict(label=f'adk-31b-native-projection-batch-gpu{gpu}-20261018-v1',kind='diagnostic',gpus=[gpu],
        cpu_threads=4,worker_threads=4,max_ram_gib=12,max_gpu_memory_mib={str(gpu):8192},timeout_seconds=600,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/files[0]),'--spec',str(spec_path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sources},decision=scope)
    validate(job);manifest=HERE/f'projection_batch_gpu{gpu}_job_v1.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,gpu=gpu,original_inputs=6,geometries=9)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--gpu',type=int,choices=(2,5),required=True)
    parser.add_argument('--admit',action='store_true');args=parser.parse_args();prepare(args.gpu,args.admit)
