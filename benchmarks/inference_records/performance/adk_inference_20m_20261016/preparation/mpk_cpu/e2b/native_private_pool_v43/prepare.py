"""Freeze and optionally admit one bounded native capture after V40 closure."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import base
from run import LABEL,OUTPUT

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/native_private_pool_v43'


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')


def main(admit):
    bundle=base.ART/'e2b_native_private_pool_candidate_v43'
    if bundle.exists() or OUTPUT.exists() or PREP.exists():raise ValueError('New immutable capture attempt required')
    old=base.ART/'e2b_native_boundary_candidate_v37/spec.json';prior=json.loads(old.read_text())
    for name,digest in prior['source_sha256'].items():
        if base.sha(name)!=digest:raise ValueError('Frozen V37 source/input changed')
    closed=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_load_hook_v42/closed_audit.json'
    if not json.loads(closed.read_text())['passed']:raise ValueError('V42 original335 controls must close first')
    proof=base.ART/'e2b_native_private_pool_CPU_v43';proof.mkdir(exist_ok=False)
    sources=sorted(p for p in HERE.iterdir() if p.is_file());pins={str(p):base.sha(p) for p in sources}
    cmd=[sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_*.py','-v']
    test=subprocess.run(cmd,capture_output=True,text=True,timeout=30,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
    (proof/'stdout.txt').write_text(test.stdout);(proof/'stderr.txt').write_text(test.stderr)
    if pins!={str(p):base.sha(p) for p in sources}:raise ValueError('Source changed during CPU checks')
    write(proof/'result.json',dict(passed=test.returncode==0,command=cmd,source_sha256=pins,CUDA_calls=0,model_startups=0,
        scope='Original worker AST/dependency preservation, original335 export guard, exact334 position/count and terminal receipt binding; no CUDA capture qualification'))
    if test.returncode:raise ValueError('Capture CPU gates failed')
    api_source='/usr/local/lib/python3.12/dist-packages/torch/cuda/memory.py'
    probe="import ast,hashlib,json;from pathlib import Path;p=Path("+repr(api_source)+");t=ast.parse(p.read_text());print(json.dumps(dict(source=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),API={n.name:ast.unparse(n) for n in t.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('MemPool','use_mem_pool')},CUDA_calls=0)))"
    api_cmd=['docker','run','--rm','--network','none','--cpus','1','--cpuset-cpus','31','--memory','1g','--entrypoint','/usr/bin/python3',prior['image'],'-B','-c',probe]
    api_result=subprocess.run(api_cmd,check=True,capture_output=True,text=True,timeout=20)
    api=json.loads(api_result.stdout)
    if set(api['API'])!={'MemPool','use_mem_pool'}:raise ValueError('Pinned image lacks the actual memory-pool API')
    write(proof/'memory_pool_API.json',dict(command=api_cmd,result=api,returncode=api_result.returncode,stderr=api_result.stderr))
    bundle.mkdir()
    names=('run.py','base.py','state_controller.py','native_worker.py','observer.py','identity.py','inventory.json','gates.py',
        'inference_e2b_native_identity.py','inference_e2b_native_state.py','inference_e2b_offline_batch_control.py','inference_bench.py')
    for name in names:shutil.copyfile(HERE/name,bundle/name)
    spec={k:v for k,v in prior.items() if k not in ('source_sha256','label','bundle','output','container')}
    spec.update(schema='e2b-native-private-pool/v43',timeout_seconds=270,label=LABEL,bundle=str(bundle),output=str(OUTPUT),container='e2b-native-private-pool-v43')
    spec['image_sources']=dict(spec['image_sources'],**{api_source:api['sha256']})
    spec['source_sha256']={str(bundle/name):base.sha(bundle/name) for name in names}
    spec['source_sha256'].update({p:d for p,d in prior['source_sha256'].items() if Path(p).parent!=old.parent})
    path=bundle/'spec.json';write(path,spec)
    entry=ROOT/'benchmarks/training_perf/inference_e2b_native_boundary.py'
    command=['/usr/bin/python3',str(entry),'--spec',str(path),'--spec-sha256',base.sha(path)]
    result=subprocess.run(command+['--check'],check=True,capture_output=True,text=True,timeout=20)
    PREP.mkdir(parents=True);shutil.copytree(bundle,PREP/'sources');shutil.copytree(proof,PREP/'CPU')
    for source in sources:shutil.copyfile(source,PREP/source.name)
    write(PREP/'frozen_entry_CPU.json',dict(passed=True,command=command+['--check'],stdout=result.stdout,CUDA_calls=0,original335_and334_gates_unchanged=True))
    queue=ROOT/'benchmarks/training_perf/gpu_queue.py'
    state=json.loads(subprocess.check_output(['/usr/bin/python3',str(queue),'status'],text=True))
    if state['paused'] or state['sensing_error'] is not None:raise ValueError('Queue unavailable')
    write(PREP/'primary_queue_check.json',state)
    job=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/prior['label']/'job.json').read_text())
    job.update(label=LABEL,command=command,timeout_seconds=400)
    pinned=[entry,Path(__file__),closed]+[p for p in PREP.rglob('*') if p.is_file()]
    job['source_sha256']={str(p):base.sha(p) for p in pinned}
    job['decision']='Bounded native-only capture with private observer allocation pool. V40 class and V42 forward/import controls both reproduce335 with registered tensors equal; V41 default-pool observer still377 and exports nothing. This attempt changes only the allocator scope of the same25 observer buffers/116888 bytes; torch.cuda.MemPool retained by Capture and use_mem_pool surrounds only the original allocation block. Native source math, weights, wrapper AST/cubins, copy/arm/take/count/epoch/position rules and V41 state-controller flow preserved. Original335 required before export and334 actual captured-copy device replays required. CPU allocation-scope/source-fidelity plus prior target/receipt guards pass; actual pinned Torch memory-pool source inspected. No claim that allocation caused previous failures, no Mirage/numerical/model/full-quality/speed claim. At most9 responses, GPU1 UUID only, Docker8CPU32GiB270s/parent300s and queue10CPU40GiB400s; GPU6 excluded. Separate1174-file private compiler cache. Tensor bytes stay on artifact disk; independently close native capture before operation successor. No automatic GPU successor.'
    jobpath=PREP/'job.json';write(jobpath,job)
    if admit:
        result=subprocess.run(['/usr/bin/python3',str(queue),'enqueue',str(jobpath)],check=True,capture_output=True,text=True)
        write(PREP/'admission.json',dict(submitted=True,label=LABEL,spec_sha256=base.sha(path),stdout=result.stdout,max_responses=9,queue_timeout_seconds=400,GPU6_excluded=True))
    print(json.dumps(dict(prepared=True,admitted=admit,label=LABEL,spec_sha256=base.sha(path))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true');main(parser.parse_args().admit)
