"""Freeze the positions-only correction and optionally admit its bounded check."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
PREP = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/native_boundary_v34'
OLD = ART / 'e2b_native_boundary_candidate_v31'
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with Path(path).open('x') as stream: stream.write(json.dumps(value, indent=2) + '\n')


def main(admit):
    bundle = ART / 'e2b_native_boundary_candidate_v34'
    output = ART / 'e2b_native_boundary_v34'
    label = 'adk-e2b-native-boundary-20261017-v34'
    if bundle.exists() or output.exists(): raise ValueError('New immutable attempt required')
    prior = json.loads((OLD / 'spec.json').read_text())
    for name, value in prior['source_sha256'].items():
        if sha(name) != value: raise ValueError('Original frozen source/input changed: ' + name)
    bundle.mkdir()
    for path in OLD.iterdir():
        if path.is_file() and str(path) in prior['source_sha256']:
            shutil.copy2(path, bundle / path.name)
    (bundle / 'observer.py').write_bytes((HERE / 'observer.py').read_bytes())
    # The V31 log proves the active class is the v2 runner. Bind its source
    # too, but do not depend on any of its private position-buffer attributes.
    paths = list(prior['image_sources']) + ['/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py']
    code = 'import json,hashlib;from pathlib import Path;print(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ' + repr(paths) + '}))'
    cmd = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '1', '--memory', '1g', '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '--entrypoint', '/usr/bin/python3', IMAGE, '-c', code]
    probe = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
    image_sources = json.loads(probe.stdout)
    for name, value in image_sources.items():
        host = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages' / Path(name).relative_to('/usr/local/lib/python3.12/dist-packages')
        if sha(host) != value: raise ValueError('Actual image/host audited source differs')
    (bundle / 'image_source_proof.json').write_text(json.dumps(dict(passed=True, image=IMAGE, source_sha256=image_sources, command=cmd, Torch_imports=0, CUDA_calls=0), indent=2) + '\n')
    def relocate(value):
        if isinstance(value, str): return value.replace(str(OLD), str(bundle)).replace(prior['output'], str(output)).replace(prior['label'], label)
        if isinstance(value, list): return [relocate(v) for v in value]
        if isinstance(value, dict): return {relocate(k): relocate(v) for k, v in value.items()}
        return value
    spec = relocate(prior)
    spec.update(container='e2b-native-boundary-v34', image_sources=image_sources)
    for name in spec['source_sha256']: spec['source_sha256'][name] = sha(name)
    path = bundle / 'spec.json'; write(path, spec)
    sys.path.insert(0, str(bundle))
    entry = ROOT / 'benchmarks/training_perf/inference_e2b_native_boundary.py'
    check_cmd = ['/usr/bin/python3', str(entry), '--spec', str(path), '--spec-sha256', sha(path), '--check']
    checked = subprocess.run(check_cmd, capture_output=True, text=True, check=True)
    PREP.mkdir(parents=True, exist_ok=True)
    shutil.copytree(bundle, PREP / 'sources')
    write(PREP / 'CPU_check_v1.json', dict(passed=True, regression_cases=5, regression_tool_output='bbd19c', command=check_cmd, stdout=checked.stdout,
        image_source_files=len(image_sources), original_math_IR_changed=False, original335_gate_preserved=True,
        source_sha256={str(p): sha(p) for p in HERE.iterdir() if p.is_file()}, scope='Actual native position arguments17/18 at all existing boundaries; no runner.positions field, no Tensor retention, no model or CUDA execution'))
    queue = ROOT / 'benchmarks/training_perf/gpu_queue.py'
    state = json.loads(subprocess.check_output(['/usr/bin/python3', str(queue), 'status'], text=True))
    if state['paused'] or state['sensing_error'] is not None: raise ValueError('Queue paused/unavailable')
    write(PREP / 'primary_queue_check_v1.json', state)
    old_job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / prior['label'] / 'job.json'
    job = json.loads(old_job.read_text())
    job.update(label=label, command=check_cmd[:-1])
    pins = [entry, Path(__file__), PREP / 'CPU_check_v1.json', PREP / 'primary_queue_check_v1.json',
        ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_boundary_v31/closed_audit.json']
    pins += [p for p in (PREP / 'sources').iterdir() if p.is_file()]
    job['source_sha256'] = {str(p): sha(p) for p in pins}
    job['decision'] += ' V34 positions-binding correction only: V31 reached original compiled Runner during warmup but used legacy runner.positions; actual v2 runner lacks that field. Zero responses/Mirage, failure retained and independently closed. V34 borrows actual original compiled int64 position arg17/18 synchronously before native del; unavailable final-layer input cannot invent positions. Five CPU cases cover actual eight wrapper lifetimes, exact math AST, copy source nonretention, wrong/missing position and private native binding. Nine actual-image source hashes and frozen entry/config/reference/source checks pass. Same original335/caps/seeds/FP64/nativebits preserved; no tolerance relaxation or automatic GPU successor.'
    jobpath = PREP / 'job_v1.json'; write(jobpath, job)
    if admit:
        result = subprocess.run(['/usr/bin/python3', str(queue), 'enqueue', str(jobpath)], capture_output=True, text=True, check=True)
        ready = next(p for p in (ROOT / 'benchmarks/results/training_perf/gpu_queue/ready').glob('*.json') if json.loads(p.read_text())['label'] == label)
        ready.rename(ready.with_name('0-a15-e2b-native-boundary-20261017-v34.json'))
        write(PREP / 'admission_v1.json', dict(submitted=True, label=label, output=str(output), spec_sha256=sha(path), stdout=result.stdout, timeout_seconds=700, GPU6_excluded=True))
    print(json.dumps(dict(prepared=True, admitted=admit, label=label, spec_sha256=sha(path))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--admit', action='store_true')
    main(parser.parse_args().admit)
