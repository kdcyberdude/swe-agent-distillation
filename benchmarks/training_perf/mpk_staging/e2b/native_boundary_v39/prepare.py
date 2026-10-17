"""Primary admission for the bounded original335 allocation isolation."""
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
PREP = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/native_boundary_v39'
LABEL = 'adk-e2b-native-allocation-20261017-v39'


def write(path, value):
    with Path(path).open('x') as stream: stream.write(json.dumps(value,indent=2)+'\n')


def main(admit):
    bundle = ART / 'e2b_native_allocation_candidate_v39'; output = ART / 'e2b_native_allocation_v39'
    if bundle.exists() or output.exists() or PREP.exists(): raise ValueError('New immutable attempt required')
    proof = ART / 'e2b_native_allocation_CPU_v39'; proof.mkdir(exist_ok=False)
    sources = sorted(p for p in HERE.iterdir() if p.is_file())
    pins = {str(p):base.sha(p) for p in sources}
    cmd = [sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_*.py','-v']
    result = subprocess.run(cmd,capture_output=True,text=True,timeout=30,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
    (proof/'stdout.txt').write_text(result.stdout);(proof/'stderr.txt').write_text(result.stderr)
    if pins != {str(p):base.sha(p) for p in sources}: raise ValueError('Source changed during CPU checks')
    write(proof/'result.json',dict(passed=result.returncode==0,returncode=result.returncode,command=cmd,
        focused_CPU_cases=12,source_sha256=pins,CUDA_calls=0,model_startups=0,
        scope='Actual allocation-prefix and native sampling/math AST comparison, CPU metadata allocation fixture, paired stop guards and terminal closure guards. No real CUDA allocation or native335 reproduction.'))
    if result.returncode: raise ValueError('CPU allocation/control/closure gates failed')
    prior = json.loads((OLD/'spec.json').read_text())
    for name,digest in prior['source_sha256'].items():
        if base.sha(name) != digest: raise ValueError('Original frozen input/source changed')
    bundle.mkdir()
    names = ('run.py','base.py','native_worker.py','observer.py','gates.py','identity.py','inference_e2b_native_identity.py','inventory.json')
    for name in names: shutil.copyfile(HERE/name,bundle/name)
    common = {k:v for k,v in prior.items() if k not in ('source_sha256','label','bundle','output','container')}
    common.update(schema='e2b-native-allocation/v39',timeout_seconds=270,label=LABEL,bundle=str(bundle),container='e2b-native-allocation-v39')
    common['source_sha256'] = {str(bundle/name):base.sha(bundle/name) for name in names}
    common['source_sha256'].update({p:d for p,d in prior['source_sha256'].items() if Path(p).parent != OLD})
    second = dict(common,phase='allocation_only',output=str(output/'allocation_only'))
    second_path = bundle/'allocation_only.json';write(second_path,second)
    first = dict(common,phase='none',output=str(output/'none'),paired_spec=str(second_path),paired_spec_sha256=base.sha(second_path),
        source_sha256=dict(common['source_sha256'],**{str(second_path):base.sha(second_path)}))
    path = bundle/'spec.json';write(path,first)
    entry = ROOT/'benchmarks/training_perf/inference_e2b_native_boundary.py'
    command = ['/usr/bin/python3',str(entry),'--spec',str(path),'--spec-sha256',base.sha(path)]
    result = subprocess.run(command+['--check'],capture_output=True,text=True,check=True,timeout=20)
    PREP.mkdir(parents=True);shutil.copytree(bundle,PREP/'sources');shutil.copytree(proof,PREP/'CPU')
    for p in sources:shutil.copyfile(p,PREP/p.name)
    write(PREP/'frozen_entry_CPU.json',dict(passed=True,command=command+['--check'],stdout=result.stdout,CUDA_calls=0,
        unchanged_original335_gate=True,source_prefix_and_footprint_preserved=True,allocation_buffers=25,allocation_bytes=116888,
        pinned_image_sources_reused=len(prior['image_sources']),previous_actual_image_worker='e2b_native_boundary_v37'))
    queue = ROOT/'benchmarks/training_perf/gpu_queue.py'
    state = json.loads(subprocess.check_output(['/usr/bin/python3',str(queue),'status'],text=True))
    if state['paused'] or state['sensing_error'] is not None: raise ValueError('Queue paused/unavailable')
    write(PREP/'primary_queue_check.json',state)
    original_job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/prior['label']/'job.json'
    job = json.loads(original_job.read_text());job.update(label=LABEL,command=command)
    pins = [entry,Path(__file__),ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_boundary_v37/closed_audit.json']
    pins += [p for p in PREP.rglob('*') if p.is_file()]
    job['source_sha256'] = {str(p):base.sha(p) for p in pins}
    job['decision'] = 'Bounded native-only observer allocation isolation after V37 target377 versus frozen335. Up to two fresh native instances, each original B6 plus firstthree B1 calls. First skips observation initialization; stop before the second if original335 fails. Second allocates the identical V37 prefix (25 buffers/116888bytes) and original arm/reset but returns before installing PyCodeCache hooks; zero callback/device-copy activity and unchanged loader required. Both share custom worker, image, original BF16 weights/config/seeds/temp0/natural512/32K/APCoff/MP0 and independent copies of original1174-file cache. Twelve CPU source/footprint/stop/closure cases and frozen paired-spec/actual entry checks pass. Original335 and all numerical/native-bit gates unchanged. Prior V37 failure remains binding. At most18 responses, no materialized input export, Mirage/model/speed/full-quality promotion or automatic GPU successor. GPU1 UUID only, sequential Docker8CPU32GiB270s phases (300s parent each), queue10CPU40GiB700s; excludesGPU6. CPU receipts cannot distinguish allocation versus graph-copy effects, requiring this bounded native control.'
    jobpath = PREP/'job.json';write(jobpath,job)
    if admit:
        result = subprocess.run(['/usr/bin/python3',str(queue),'enqueue',str(jobpath)],capture_output=True,text=True,check=True)
        ready = next(p for p in (ROOT/'benchmarks/results/training_perf/gpu_queue/ready').glob('*.json') if json.loads(p.read_text())['label']==LABEL)
        ready.rename(ready.with_name('0-a15-e2b-native-allocation-20261017-v39.json'))
        write(PREP/'admission.json',dict(submitted=True,label=LABEL,spec_sha256=base.sha(path),stdout=result.stdout,
            max_responses=18,Docker_phase_seconds=270,queue_timeout_seconds=700,GPU6_excluded=True))
    print(json.dumps(dict(prepared=True,admitted=admit,label=LABEL,spec_sha256=base.sha(path))))


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true');main(parser.parse_args().admit)
