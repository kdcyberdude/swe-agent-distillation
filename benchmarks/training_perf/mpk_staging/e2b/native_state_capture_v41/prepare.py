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
PREP=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/native_state_capture_v41'


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')


def main(admit):
    bundle=base.ART/'e2b_native_state_capture_candidate_v41'
    if bundle.exists() or OUTPUT.exists() or PREP.exists():raise ValueError('New immutable capture attempt required')
    old=base.ART/'e2b_native_boundary_candidate_v37/spec.json';prior=json.loads(old.read_text())
    for name,digest in prior['source_sha256'].items():
        if base.sha(name)!=digest:raise ValueError('Frozen V37 source/input changed')
    closed=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_worker_class_v40/closed_audit.json'
    if not json.loads(closed.read_text())['passed']:raise ValueError('V40 original335 controls must close first')
    proof=base.ART/'e2b_native_state_capture_CPU_v41';proof.mkdir(exist_ok=False)
    sources=sorted(p for p in HERE.iterdir() if p.is_file());pins={str(p):base.sha(p) for p in sources}
    cmd=[sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_*.py','-v']
    test=subprocess.run(cmd,capture_output=True,text=True,timeout=30,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
    (proof/'stdout.txt').write_text(test.stdout);(proof/'stderr.txt').write_text(test.stderr)
    if pins!={str(p):base.sha(p) for p in sources}:raise ValueError('Source changed during CPU checks')
    write(proof/'result.json',dict(passed=test.returncode==0,command=cmd,source_sha256=pins,CUDA_calls=0,model_startups=0,
        scope='Original worker AST/dependency preservation, original335 export guard, exact334 position/count and terminal receipt binding; no CUDA capture qualification'))
    if test.returncode:raise ValueError('Capture CPU gates failed')
    bundle.mkdir()
    names=('run.py','base.py','state_controller.py','native_worker.py','observer.py','identity.py','inventory.json','gates.py',
        'inference_e2b_native_identity.py','inference_e2b_native_state.py','inference_e2b_offline_batch_control.py','inference_bench.py')
    for name in names:shutil.copyfile(HERE/name,bundle/name)
    spec={k:v for k,v in prior.items() if k not in ('source_sha256','label','bundle','output','container')}
    spec.update(schema='e2b-native-state-capture/v41',timeout_seconds=270,label=LABEL,bundle=str(bundle),output=str(OUTPUT),container='e2b-native-state-capture-v41')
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
    job['decision']='One bounded native-only capture after both V40 automatic/empty-subclass controls reproduced original335 and independent closure verified621 identical registered tensors. Attach unchanged V37 observer/native worker/binary reader/inventory to that state-controller flow, with no pre-request identity RPC. Original worker AST differs only by explicit class, target arm and gated capture export; original history/config/weights/seeds/temp0/natural512/32K/APCoff/MP0/cache1174 unchanged. Require original335 before take/export and334 actual device replays/epoch1/final consumed position. No root-cause, full-prefix, Mirage, numerical/model/full-quality or speed claim. At most9 responses, one GPU1 UUID, Docker8CPU32GiB270s/parent300s, queue10CPU40GiB400s; GPU6/unrelated services excluded. CPU tests, frozen entry/source checks and retained V40 evidence pass; cheaper controls cannot supply actual materialized native inputs. Tensor payload remains private on artifact disk; independent CPU closure required; no automatic GPU successor.'
    jobpath=PREP/'job.json';write(jobpath,job)
    if admit:
        result=subprocess.run(['/usr/bin/python3',str(queue),'enqueue',str(jobpath)],check=True,capture_output=True,text=True)
        write(PREP/'admission.json',dict(submitted=True,label=LABEL,spec_sha256=base.sha(path),stdout=result.stdout,max_responses=9,queue_timeout_seconds=400,GPU6_excluded=True))
    print(json.dumps(dict(prepared=True,admitted=admit,label=LABEL,spec_sha256=base.sha(path))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true');main(parser.parse_args().admit)
