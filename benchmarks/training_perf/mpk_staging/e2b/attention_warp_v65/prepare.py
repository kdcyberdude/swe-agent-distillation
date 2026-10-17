"""Close actual-input CPU preflight and freeze a bounded attention operation job."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from run import ART,ROOT,IMAGE,LABEL,sha,write

HERE=Path(__file__).resolve().parent
REC=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
PREP=REC/'preparation/mpk_cpu/e2b/attention_warp_v65'
SOURCE=ART/'compiled_gelu_runtime_v33/source'


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU-only preparation required')
    bundle=ART/'e2b_attention_warp_candidate_v65';output=ART/'e2b_attention_warp_v65'
    if bundle.exists() or output.exists() or PREP.exists():raise ValueError('New immutable operation attempt required')
    proof=ART/'e2b_attention_warp_preparation_v65';proof.mkdir()
    audit=REC/'e2b_full_step_v62/closed_audit.json';retention=audit.parent/'retention.json'
    payload=ART/'e2b_full_step_v62/mpk/actual_attention_inputs.pt'
    closed=json.loads(audit.read_text())
    assert all(closed[name] for name in ('registered_tensors_equal','native_cache_verified','actual_full_model_trace_verified'))
    source_pins={str(p):sha(p) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    tests=[sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_*.py','-v']
    result=subprocess.run(tests,capture_output=True,text=True,timeout=30)
    write(proof/'tests.json',dict(command=tests,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));result.check_returncode()
    from screen import validate_cases,reference,compare
    import torch
    cases=validate_cases(torch.load(payload,map_location='cpu',weights_only=True))
    cpu={name:compare(case['control_output'],reference(case)) for name,case in cases.items()}
    if not all(row['passed'] for row in cpu.values()):raise ValueError('Original actual callback fails FP64 before GPU admission')
    write(proof/'actual_FP64_preflight.json',dict(passed=True,cases=cpu,payload_sha256=sha(payload),CUDA_calls=0))
    probe='from pathlib import Path;import hashlib,json;names=("v1/attention/backends/triton_attn.py","v1/attention/ops/triton_unified_attention.py");root=Path("/usr/local/lib/python3.12/dist-packages/vllm");print(json.dumps({str(root/name):hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}))'
    command=['docker','run','--rm','--network','none','--cpus','1','--cpuset-cpus','31','--memory','1g','-e','CUDA_VISIBLE_DEVICES=','--entrypoint','/usr/bin/python3',IMAGE,'-B','-c',probe]
    result=subprocess.run(command,capture_output=True,text=True,timeout=30);result.check_returncode()
    image_sources=json.loads(result.stdout);write(proof/'image_ABI.json',dict(command=command,image_sources=image_sources,CUDA_calls=0))
    sealed=SOURCE.parent/'sealed_manifest.json';manifest=json.loads(sealed.read_text())
    for name,digest in manifest['files_sha256'].items():
        if sha(SOURCE/name)!=digest:raise ValueError('Original sealed runtime33 changed')
    shutil.copytree(HERE,bundle,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    cache=ART/'e2b_full_step_v62/generation/integration/native_cache_checks.json'
    checked=json.loads(cache.read_text())
    external=[audit,retention,payload,cache,sealed,SOURCE/'include/mirage/persistent_kernel/tasks/common/bfloat16.h',SOURCE/'include/mirage/persistent_kernel/tasks/gemma4/gemma4_attention.cuh']
    pins={str(p):sha(p) for p in bundle.rglob('*') if p.is_file()}
    pins.update({str(p):sha(p) for p in external})
    spec=dict(schema='e2b-attention-warp/v65',label=LABEL,uuid='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',image=IMAGE,
        bundle=str(bundle),output=str(output),runtime_source=str(SOURCE),payload=str(payload),
        capture_audit=str(audit),capture_retention=str(retention),
        native_block_sizes={layer:checked[str(case['owner'])]['source_shape'][2] for layer,case in cases.items()},
        limits=dict(relative_l2=.01,max_error_over_reference_rms=.1),candidate_exact_control_required=True,
        image_sources=image_sources,source_sha256=pins,
        mounts=sorted(set(map(str,[bundle,SOURCE/'include',*external]))))
    path=bundle/'spec.json';write(path,spec)
    # Reuse the existing hash-pinned controller entry: read_spec/outer are the
    # common CPU-only interface, and this run.py owns the operation schema.
    entry=ROOT/'benchmarks/training_perf/inference_e2b_full_step.py'
    command=['/usr/bin/python3',str(entry),'--spec',str(path),'--spec-sha256',sha(path)]
    result=subprocess.run(command+['--check'],capture_output=True,text=True,timeout=30)
    write(proof/'host_entry.json',dict(command=command+['--check'],returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));result.check_returncode()
    image=['docker','run','--rm','--network','none','--cpus','1','--cpuset-cpus','31','--memory','1g','-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONDONTWRITEBYTECODE=1']
    for mount in [str(entry),*spec['mounts']]:image+=['--mount',f'type=bind,source={mount},target={mount},readonly']
    image+=['--entrypoint','/usr/bin/python3',IMAGE,'-B',str(entry),*command[2:],'--check']
    result=subprocess.run(image,capture_output=True,text=True,timeout=30)
    write(proof/'image_entry.json',dict(command=image,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));result.check_returncode()
    assert source_pins=={str(p):sha(p) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    write(proof/'result.json',dict(passed=True,CPU_cases=5,source_sha256=source_pins,spec_sha256=sha(path),CUDA_calls=0,model_startups=0,full_quality=False,speed_qualified=False))
    PREP.mkdir();shutil.copytree(bundle,PREP/'sources');shutil.copytree(proof,PREP/'CPU')
    job=dict(label=LABEL,kind='diagnostic',gpus=[1],cpu_threads=6,worker_threads=1,max_ram_gib=16,timeout_seconds=240,command=command,
        source_sha256={str(p):sha(p) for p in [entry,*[f for f in PREP.rglob('*') if f.is_file()]]},
        decision='V65 operation-only actual-input attention screen after V62 capture/strict full-model trace,621 original tensor and15 exact KV handoff closure. Three actual layer0/4/15 BF16 Q/K/V/output cases at position112, covering local/global/shared KV. Source33 and current callback preserved. Process four positions concurrently, one per warp, with each warp reproducing the original128-thread binary dot tree. Maximum uses finite associative max; denominator and BF16-probability/value accumulation remain in original ascending-position order. This targets serial cache-position overhead after V63 exact callback screen passed but improved only6-10%. require exact current/captured BF16 bits, and native pinned vLLM unified Triton2D/current/candidate finite FP64 relativeL2<=.01,maxerror/RMS<=.1, with outlier distributions. Five CPU cases and actual host/image pin checks first. Native2D is an operation control, not production3D timing. Short paired old/new CUDA-event screens only after numerical pass. No fullmodel/quality/long-context/final600s promotion. Cheap CPU analysis cannot validate compiled shuffle semantics or native represented-input accuracy. Docker4CPU12GiB180s,parent210s,queue6CPU16GiB240s,GPU1 UUID only,GPU6excluded. No automatic successor.')
    write(PREP/'job.json',job)
    print(json.dumps(dict(prepared=True,label=LABEL,spec_sha256=sha(path),CPU_cases=5,admitted=False)))


if __name__=='__main__':main()
