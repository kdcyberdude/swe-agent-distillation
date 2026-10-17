"""Bounded CPU-only full-worker resource build for the four-position callback."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from compile_full import sha,write

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU-only build')
    prior=ART/'compiled_gelu_runtime_v33';runtime=ART/'attention_runtime_v66'
    runtime.mkdir();shutil.copytree(prior/'source',runtime/'source',symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    relative='include/mirage/persistent_kernel/tasks/gemma4/gemma4_attention.cuh'
    shutil.copyfile(ART/'e2b_attention_warp_candidate_v65/attention.cuh',runtime/'source'/relative)
    manifest=json.loads((prior/'sealed_manifest.json').read_text());original=manifest['files_sha256']
    current={name:sha(runtime/'source'/name) for name in original}
    changed=[name for name in original if current[name]!=original[name]];assert changed==[relative]
    manifest.update(files_sha256=current,parent_manifest_sha256=sha(prior/'sealed_manifest.json'),source=str(runtime/'source'),changed_files=changed,
        scope='Only V65 four-position same-tree attention header differs from runtime33; numerical and actual model admission remain separate.')
    write(runtime/'sealed_manifest.json',manifest)
    bundle=ART/'e2b_attention_model_build_candidate_v66';output=ART/'e2b_attention_model_CPU_v66'
    shutil.copytree(HERE,bundle,ignore=shutil.ignore_patterns('__pycache__','*.pyc'));output.mkdir();(output/'tmp').mkdir()
    deps=ART/'runtime_dependencies_v2/python_deps';source=runtime/'source'
    command=['docker','run','--rm','--network','none','--cpus','1','--cpuset-cpus','30','--memory','8g',
        '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONDONTWRITEBYTECODE=1',
        '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-e','MAX_JOBS=1',
        '-e','TMPDIR='+str(output/'tmp'),'-e','PYTHONPATH='+':'.join(map(str,(bundle,source/'python',deps)))]
    mounts=[runtime,bundle,deps,ART/'e2b_model_gelu_CPU_v54/generated/full_e2b.cu',ART/'e2b_model_gelu_CPU_v54/generated/full_e2b_task_graph.json']
    mounts += [(source/'deps'/name).resolve() for name in ('cutlass','json','z3')]
    for path in mounts:command+=['--mount',f'type=bind,source={path},target={path},readonly']
    command+=['--mount',f'type=bind,source={output},target={output}','--entrypoint','/usr/bin/timeout',IMAGE,
        '--signal=TERM','--kill-after=10s','240s','/usr/bin/python3','-B',str(bundle/'worker.py')]
    pins={str(p):sha(p) for p in [*HERE.iterdir(),*bundle.iterdir(),runtime/'sealed_manifest.json',*mounts[-5:-3]] if p.is_file()}
    write(output/'admission.json',dict(CPU_only=True,GPU_jobs=0,cost_bound_seconds=240,CPU_cores=[30],memory_GiB=8,command=command,source_sha256=pins,
        decision='Compile existing full20167-task worker against only V65 four-position same-tree attention header. CPU resource proof runs independently while operation screen is pending; any GPU model admission requires successful independent V65 numerical closure. No symbolic bindings execute. Both SM89/120 precise full-worker resources/dependencies/spills retained.',
        memory=subprocess.check_output(['free','-b'],text=True),disk=dict(zip(('total','used','free'),shutil.disk_usage(ART)))))
    started=time.monotonic()
    result=subprocess.run(command,capture_output=True,text=True,timeout=255)
    (output/'stdout.txt').write_text(result.stdout);(output/'stderr.txt').write_text(result.stderr)
    write(output/'outer_receipt.json',dict(returncode=result.returncode,seconds=time.monotonic()-started,command=command,source_sha256=pins,GPU_jobs=0))
    prep=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/attention_model_build_v66'
    prep.mkdir();shutil.copytree(bundle,prep/'sources')
    for name in ('admission.json','stdout.txt','stderr.txt','outer_receipt.json'):shutil.copyfile(output/name,prep/name)
    for name in ('compile_receipt.json','sm89.stdout','sm89.stderr','sm89.resources','sm120.stdout','sm120.stderr','sm120.resources'):
        path=output/'generated'/name
        if path.exists():shutil.copyfile(path,prep/name)
    print(json.dumps(dict(returncode=result.returncode,seconds=time.monotonic()-started,GPU_jobs=0)))
    print(result.stdout[-1500:])
    if result.returncode:print(result.stderr[-2500:]);raise SystemExit(result.returncode)


if __name__=='__main__':main()
