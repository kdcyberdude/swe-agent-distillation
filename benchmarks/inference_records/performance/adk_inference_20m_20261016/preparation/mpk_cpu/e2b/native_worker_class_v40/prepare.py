"""Primary admission for original335 automatic versus passthrough workers."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import base

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ART = base.ART
OLD = ART / 'e2b_native_boundary_candidate_v37'
PREP = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/native_worker_class_v40'
LABEL = 'adk-e2b-native-worker-class-20261017-v40'


def write(path, value):
    with Path(path).open('x') as stream: stream.write(json.dumps(value,indent=2)+'\n')


def main(admit):
    bundle = ART / 'e2b_native_worker_class_candidate_v40'; output = ART / 'e2b_native_worker_class_v40'
    if bundle.exists() or output.exists() or PREP.exists(): raise ValueError('New immutable attempt required')
    proof = ART / 'e2b_native_worker_class_CPU_v40'; proof.mkdir(exist_ok=False)
    sources = sorted(p for p in HERE.iterdir() if p.is_file())
    pins = {str(p):base.sha(p) for p in sources}
    cmd = [sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_*.py','-v']
    result = subprocess.run(cmd,capture_output=True,text=True,timeout=30,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
    (proof/'stdout.txt').write_text(result.stdout);(proof/'stderr.txt').write_text(result.stderr)
    if pins != {str(p):base.sha(p) for p in sources}: raise ValueError('Source changed during CPU checks')
    write(proof/'result.json',dict(passed=result.returncode==0,returncode=result.returncode,command=cmd,
        focused_CPU_cases=8,source_sha256=pins,CUDA_calls=0,model_startups=0,
        scope='Original state-controller AST comparison, empty subclass structure, paired stop guards and terminal closure guards. No real CUDA allocation or native335 reproduction.'))
    if result.returncode: raise ValueError('CPU allocation/control/closure gates failed')
    prior = json.loads((OLD/'spec.json').read_text())
    for name,digest in prior['source_sha256'].items():
        if base.sha(name) != digest: raise ValueError('Original frozen input/source changed')
    bundle.mkdir()
    names = ('run.py','base.py','native_worker.py','gates.py','state_controller.py','inference_e2b_native_identity.py','inference_e2b_native_state.py','inference_e2b_offline_batch_control.py','inference_bench.py')
    for name in names: shutil.copyfile(HERE/name,bundle/name)
    common = {k:v for k,v in prior.items() if k not in ('source_sha256','label','bundle','output','container')}
    common.update(schema='e2b-native-worker-class/v40',timeout_seconds=270,label=LABEL,bundle=str(bundle),container='e2b-native-worker-class-v40')
    common['source_sha256'] = {str(bundle/name):base.sha(bundle/name) for name in names}
    common['source_sha256'].update({p:d for p,d in prior['source_sha256'].items() if Path(p).parent != OLD})
    second = dict(common,phase='passthrough',output=str(output/'passthrough'))
    second_path = bundle/'passthrough.json';write(second_path,second)
    first = dict(common,phase='auto',output=str(output/'auto'),paired_spec=str(second_path),paired_spec_sha256=base.sha(second_path),
        source_sha256=dict(common['source_sha256'],**{str(second_path):base.sha(second_path)}))
    path = bundle/'spec.json';write(path,first)
    entry = ROOT/'benchmarks/training_perf/inference_e2b_native_boundary.py'
    command = ['/usr/bin/python3',str(entry),'--spec',str(path),'--spec-sha256',base.sha(path)]
    result = subprocess.run(command+['--check'],capture_output=True,text=True,check=True,timeout=20)
    PREP.mkdir(parents=True);shutil.copytree(bundle,PREP/'sources');shutil.copytree(proof,PREP/'CPU')
    for p in sources:shutil.copyfile(p,PREP/p.name)
    write(PREP/'frozen_entry_CPU.json',dict(passed=True,command=command+['--check'],stdout=result.stdout,CUDA_calls=0,
        unchanged_original335_gate=True,original_state_worker_AST_preserved=True,focused_CPU_cases=8,
        pinned_image_sources_reused=len(prior['image_sources']),previous_actual_image_worker='e2b_native_boundary_v37'))
    queue = ROOT/'benchmarks/training_perf/gpu_queue.py'
    state = json.loads(subprocess.check_output(['/usr/bin/python3',str(queue),'status'],text=True))
    if state['paused'] or state['sensing_error'] is not None: raise ValueError('Queue paused/unavailable')
    write(PREP/'primary_queue_check.json',state)
    original_job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/prior['label']/'job.json'
    job = json.loads(original_job.read_text());job.update(label=LABEL,command=command)
    pins = [entry,Path(__file__),ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_allocation_v39/closed_audit.json']
    pins += [p for p in PREP.rglob('*') if p.is_file()]
    job['source_sha256'] = {str(p):base.sha(p) for p in pins}
    job['decision'] = 'Bounded native-only worker-class isolation after no-observer V39 reproduced all nine V37 responses, target377 versus original335. No allocations or copy hooks are needed to reproduce that mismatch. Reuse exact frozen earlier state-controller worker and four dependencies; its only AST change selects an empty passthrough subclass in phase2. Phase1 uses automatic native worker selection. No execution overrides, buffer allocation, pre-request identity RPC or observation hooks. Both retain the original post-response registered-state/settings RPC. Stop before phase2 unless phase1 exactly reproduces original335. Original BF16 weights/config/seeds/temp0/natural512/32K/APCoff/MP0 and separate1174-file cache copies preserved. Eight CPU source/structure/stop/closure cases and frozen actual-entry/paired-source checks pass. At most18 responses/two fresh instances, no Mirage, input snapshots, numerical/model/full-quality/speed promotion or automatic GPU successor. GPU1 UUID only, sequential Docker8CPU32GiB270s phases/300s parent each, queue10CPU40GiB700s; GPU6 excluded. CPU evidence cannot resolve the runtime-class difference; this bounded control separates it while all original gates remain binding.'
    jobpath = PREP/'job.json';write(jobpath,job)
    if admit:
        result = subprocess.run(['/usr/bin/python3',str(queue),'enqueue',str(jobpath)],capture_output=True,text=True,check=True)
        ready = next(p for p in (ROOT/'benchmarks/results/training_perf/gpu_queue/ready').glob('*.json') if json.loads(p.read_text())['label']==LABEL)
        ready.rename(ready.with_name('0-a15-e2b-native-worker-class-20261017-v40.json'))
        write(PREP/'admission.json',dict(submitted=True,label=LABEL,spec_sha256=base.sha(path),stdout=result.stdout,
            max_responses=18,Docker_phase_seconds=270,queue_timeout_seconds=700,GPU6_excluded=True))
    print(json.dumps(dict(prepared=True,admitted=admit,label=LABEL,spec_sha256=base.sha(path))))


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true');main(parser.parse_args().admit)
