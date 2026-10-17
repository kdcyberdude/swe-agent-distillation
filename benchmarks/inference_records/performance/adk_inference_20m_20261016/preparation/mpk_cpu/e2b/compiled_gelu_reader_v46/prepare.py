"""Retain a CPU-verified reader; the failed numerical gate forbids admission."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import screen

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
REC=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
PREP=REC/'preparation/mpk_cpu/e2b/compiled_gelu_reader_v46'
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')


def expected_rejection(command,env=None):
    result=subprocess.run(command,capture_output=True,text=True,timeout=45,env=env)
    if result.returncode!=1 or 'Actual native FP64 gate fails before GPU admission' not in result.stderr:
        raise ValueError('Expected unchanged numerical-gate rejection: '+result.stderr)
    return dict(command=command,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,
        expected_gate_rejection=True,CUDA_calls=0,device_modules_imported=False)


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU-only preparation')
    bundle=screen.ART/'e2b_compiled_gelu_reader_candidate_v46'
    proof=screen.ART/'e2b_compiled_gelu_reader_CPU_v46'
    if bundle.exists() or proof.exists() or PREP.exists():raise ValueError('New immutable reader attempt required')
    sources=sorted(p for p in HERE.iterdir() if p.is_file());pins={str(p):screen.sha(p) for p in sources}
    proof.mkdir()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    tests=[sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_*.py','-v']
    result=subprocess.run(tests,capture_output=True,text=True,timeout=30,env=env)
    (proof/'stdout.txt').write_text(result.stdout);(proof/'stderr.txt').write_text(result.stderr)
    if result.returncode or pins!={str(p):screen.sha(p) for p in sources}:raise ValueError('Reader CPU regressions or source pins failed')
    bundle.mkdir()
    for name in ('screen.py','outer.py'):shutil.copyfile(HERE/name,bundle/name)
    native=screen.NATIVE_RECORDS
    floor=REC/'preparation/mpk_cpu/e2b/native_previous_copy_v45/native_GELU_FP64_floor_CPU_v1.json'
    names=[bundle/'screen.py',bundle/'outer.py',native/'closed_audit.json',native/'retention.json',
        native/'generation/outputs.jsonl',native/'generation/bindings.json',screen.NATIVE_PAYLOAD,floor,
        screen.SOURCE.parent/'sealed_manifest.json',screen.ART/'runtime_dependencies_v2/manifest.json']
    spec=dict(schema='e2b-two-compiled-gelu/v46',label='adk-e2b-compiled-gelu-reader-20261017-v46',
        uuid=screen.UUID,source=str(screen.SOURCE),output=str(screen.ART/'e2b_compiled_gelu_reader_v46/generation'),
        native_audit=str(native/'closed_audit.json'),native_capture_payload=str(screen.NATIVE_PAYLOAD),native_floor=str(floor),
        dependency_manifest=str(screen.ART/'runtime_dependencies_v2/manifest.json'),dependencies=str(screen.ART/'runtime_dependencies_v2/python_deps'),
        relative_l2_limit=.01,max_error_over_rms_limit=.1,native_BF16_bits_required=True,
        source_sha256={str(p):screen.sha(p) for p in names})
    path=bundle/'spec.json';write(path,spec)
    values,history,token=screen.read_capture(spec)
    floors={str(layer):screen.compare(values[f'layer{layer}.gelu_output']['value'],values[f'layer{layer}.gelu_output']['value'],values[f'layer{layer}.gate_output']['value']) for layer,width in screen.LAYERS}
    if all(row['passed'] for row in floors.values()):raise ValueError('This attempt must retain the known failed native floor')
    write(proof/'actual_capture.json',dict(reader_passed=True,history_tokens=len(history),actual_position=445,input_token=token,
        actual_native_FP64=floors,operation_qualified=False,CUDA_calls=0,payload_sha256=screen.sha(screen.NATIVE_PAYLOAD)))
    entry=ROOT/'benchmarks/training_perf/inference_e2b_compiled_gelu.py'
    command=['/usr/bin/python3',str(entry),'--spec',str(path),'--spec-sha256',screen.sha(path),'--check']
    write(proof/'host_entry_rejection.json',expected_rejection(command,env))
    mounts=[bundle,native,floor.parent,screen.NATIVE_PAYLOAD,screen.SOURCE.parent,
        Path(spec['dependencies']).parent,entry]
    mounts += [(screen.SOURCE/'deps'/name).resolve() for name in ('cutlass','json','z3')]
    image=['docker','run','--rm','--network','none','--cpus','1','--cpuset-cpus','31','--memory','4g',
        '-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONDONTWRITEBYTECODE=1']
    for source in mounts:image += ['--mount',f'type=bind,source={source},target={source},readonly']
    image += ['--entrypoint','/usr/bin/python3',IMAGE,'-B',str(entry)]+command[2:]
    write(proof/'actual_image_entry_rejection.json',expected_rejection(image))
    if pins!={str(p):screen.sha(p) for p in sources}:raise ValueError('Reader source changed during checks')
    write(proof/'result.json',dict(passed=True,scope='Reader/provenance/CPU regression and real-image rejection guards only',
        CPU_cases=7,source_sha256=pins,CUDA_calls=0,model_startups=0,operation_qualified=False,
        numerical_policy_changed=False,GPU_jobs_admitted=0,original_numerical_limits=[.01,.1],native_BF16_bits_required=True))
    PREP.mkdir(parents=True);shutil.copytree(bundle,PREP/'sources');shutil.copytree(proof,PREP/'CPU')
    for source in sources:shutil.copyfile(source,PREP/source.name)
    print(json.dumps(dict(prepared=True,reader_CPU_checks_passed=True,actual_image_gate_rejection=True,
        operation_qualified=False,GPU_jobs_admitted=0,numerical_policy_changed=False,spec_sha256=screen.sha(path))))


if __name__=='__main__':main()
