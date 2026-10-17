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
PREP=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/native_position_copy_v44'


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')


def main(admit):
    bundle=base.ART/'e2b_native_position_copy_candidate_v44'
    if bundle.exists() or OUTPUT.exists() or PREP.exists():raise ValueError('New immutable capture attempt required')
    old=base.ART/'e2b_native_boundary_candidate_v37/spec.json';prior=json.loads(old.read_text())
    for name,digest in prior['source_sha256'].items():
        if base.sha(name)!=digest:raise ValueError('Frozen V37 source/input changed')
    closed=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_private_pool_v43/closed_audit.json'
    if not json.loads(closed.read_text())['completed']:raise ValueError('V43 terminal failure must be retained first')
    previous=closed.parent/'generation/outputs.jsonl'
    rows=[json.loads(s) for s in previous.read_text().splitlines()]
    if len(rows)!=9:raise ValueError('All nine V43 responses required')
    from gates import compare_native_target
    compare_native_target(rows[-1],json.loads(Path(prior['reference']).read_text()))
    proof=base.ART/'e2b_native_position_copy_CPU_v44';proof.mkdir(exist_ok=False)
    sources=sorted(p for p in HERE.iterdir() if p.is_file());pins={str(p):base.sha(p) for p in sources}
    cmd=[sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_*.py','-v']
    test=subprocess.run(cmd,capture_output=True,text=True,timeout=30,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
    (proof/'stdout.txt').write_text(test.stdout);(proof/'stderr.txt').write_text(test.stderr)
    if pins!={str(p):base.sha(p) for p in sources}:raise ValueError('Source changed during CPU checks')
    write(proof/'result.json',dict(passed=test.returncode==0,command=cmd,source_sha256=pins,CUDA_calls=0,model_startups=0,
        scope='Original worker AST/dependency preservation, original335 export guard, exact334 position/count and terminal receipt binding; no CUDA capture qualification'))
    write(proof/'prior_native335.json',dict(passed=True,source=str(previous),sha256=base.sha(previous),responses=9,
        original335_exact=True,capture_failed_on_extra_observed_position=True))
    if test.returncode:raise ValueError('Capture CPU gates failed')
    api_source='/usr/local/lib/python3.12/dist-packages/torch/cuda/memory.py'
    probe="import ast,hashlib,json;from pathlib import Path;p=Path("+repr(api_source)+");t=ast.parse(p.read_text());print(json.dumps(dict(source=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),API={n.name:ast.unparse(n) for n in t.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('MemPool','use_mem_pool')},CUDA_calls=0)))"
    api_cmd=['docker','run','--rm','--network','none','--cpus','1','--cpuset-cpus','31','--memory','1g','--entrypoint','/usr/bin/python3',prior['image'],'-B','-c',probe]
    api_result=subprocess.run(api_cmd,check=True,capture_output=True,text=True,timeout=20)
    api=json.loads(api_result.stdout)
    if set(api['API'])!={'MemPool','use_mem_pool'}:raise ValueError('Pinned image lacks the actual memory-pool API')
    write(proof/'memory_pool_API.json',dict(command=api_cmd,result=api,returncode=api_result.returncode,stderr=api_result.stderr))
    compile_cmd=['docker','run','--rm','--network','none','--cpus','1','--cpuset-cpus','31','--memory','4g',
        '-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONDONTWRITEBYTECODE=1','-e','TRITON_CACHE_DIR=/proof/cache',
        '--mount',f'type=bind,source={HERE},target={HERE},readonly',
        '--mount',f'type=bind,source={proof},target=/proof','--entrypoint','/usr/bin/python3',prior['image'],
        '-B',str(HERE/'compile_copy.py')]
    compile_result=subprocess.run(compile_cmd,capture_output=True,text=True,timeout=60)
    write(proof/'actual_copy_compile.json',dict(command=compile_cmd,returncode=compile_result.returncode,
        stdout=compile_result.stdout,stderr=compile_result.stderr,CUDA_calls=0))
    if compile_result.returncode or not json.loads(compile_result.stdout)['passed']:raise ValueError('Actual position-copy compile failed')
    bundle.mkdir()
    names=('run.py','base.py','state_controller.py','native_worker.py','observer.py','capture_copy.py','identity.py','inventory.json','gates.py',
        'inference_e2b_native_identity.py','inference_e2b_native_state.py','inference_e2b_offline_batch_control.py','inference_bench.py')
    for name in names:shutil.copyfile(HERE/name,bundle/name)
    spec={k:v for k,v in prior.items() if k not in ('source_sha256','label','bundle','output','container')}
    spec.update(observation_positions=[112,445],schema='e2b-native-position-copy/v44',timeout_seconds=270,label=LABEL,bundle=str(bundle),output=str(OUTPUT),container='e2b-native-position-copy-v44')
    spec['image_sources']=dict(spec['image_sources'],**{api_source:api['sha256']})
    spec['source_sha256']={str(bundle/name):base.sha(bundle/name) for name in names}
    spec['source_sha256'].update({p:d for p,d in prior['source_sha256'].items() if Path(p).parent!=old.parent})
    path=bundle/'spec.json';write(path,spec)
    entry=ROOT/'benchmarks/training_perf/inference_e2b_native_boundary.py'
    command=['/usr/bin/python3',str(entry),'--spec',str(path),'--spec-sha256',base.sha(path)]
    result=subprocess.run(command+['--check'],check=True,capture_output=True,text=True,timeout=20)
    PREP.mkdir(parents=True);shutil.copytree(bundle,PREP/'sources');shutil.copytree(proof,PREP/'CPU',ignore=shutil.ignore_patterns('cache'))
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
    job['decision']='Native-only position-bounded observation after V43 private-pool run reproduced original335 but unfiltered trace counted335 copies and ended at446, one beyond required useful445. Preserve original335 output gate and strict334 counted snapshots/epoch1/position445. Replace only observation copies/counters with one device-conditional bit-preserving BF16/int64 copy; permit observed actual positions112..445 and ignore other work, including the extra446. No native math/IR/cubin/input/sampling/cache/settings changes or reference relaxation. Original25 buffers remain in owned private pool. CPU source/position/count/receipt tests and actual pinned-image Triton compile both architectures must pass before admission. At most9 responses, one GPU1 UUID, Docker8CPU32GiB270s/parent300s and queue10CPU40GiB400s; GPU6 excluded. Native335, six finite actual boundaries,334 actual captured-copy replays and independent closure required. Tensor payloads private on artifact disk. No Mirage/numerical/model/full-quality/speed claim or automatic GPU successor.'
    jobpath=PREP/'job.json';write(jobpath,job)
    if admit:
        result=subprocess.run(['/usr/bin/python3',str(queue),'enqueue',str(jobpath)],check=True,capture_output=True,text=True)
        write(PREP/'admission.json',dict(submitted=True,label=LABEL,spec_sha256=base.sha(path),stdout=result.stdout,max_responses=9,queue_timeout_seconds=400,GPU6_excluded=True))
    print(json.dumps(dict(prepared=True,admitted=admit,label=LABEL,spec_sha256=base.sha(path))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true');main(parser.parse_args().admit)
