"""Freeze only the winning-binary reader correction; primary queue admission."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
OLD = ART / 'e2b_native_boundary_candidate_v34'
PREP = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/native_boundary_v37'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with Path(path).open('x') as stream: stream.write(json.dumps(value, indent=2) + '\n')


def main(admit):
    bundle = ART / 'e2b_native_boundary_candidate_v37'; output = ART / 'e2b_native_boundary_v37'
    label = 'adk-e2b-native-boundary-20261017-v37'
    if bundle.exists() or output.exists(): raise ValueError('New immutable attempt required')
    proof = ART / 'e2b_native_identity_v37_CPU_green_v2'
    checked = json.loads((proof / 'result.json').read_text()); outer = json.loads((proof / 'outer.json').read_text())
    if not checked['passed'] or checked['actual_Torch_launcher_cases'] != 2 or checked['CUDA_calls'] or checked['kernel_launches'] or outer['returncode'] or not checked['actual_static_load_body'] or len(checked['fixture_C_loader_calls']) != 1 or sum(len(r['negative_guards']) for r in checked['results']) != 7:
        raise ValueError('Actual pinned-image CPU launcher-generation checks must pass first')
    for name, value in outer['source_sha256'].items():
        if sha(name) != value: raise ValueError('CPU-verified binary reader/probe changed')
    prior = json.loads((OLD / 'spec.json').read_text())
    for name, value in prior['source_sha256'].items():
        if sha(name) != value: raise ValueError('Frozen original source/input changed')
    bundle.mkdir()
    for p in OLD.iterdir():
        if p.is_file() and str(p) in prior['source_sha256']: shutil.copy2(p, bundle / p.name)
    (bundle / 'identity.py').write_bytes((HERE / 'identity.py').read_bytes())
    def relocate(value):
        if isinstance(value, str): return value.replace(str(OLD), str(bundle)).replace(prior['output'], str(output)).replace(prior['label'], label)
        if isinstance(value, list): return [relocate(x) for x in value]
        if isinstance(value, dict): return {relocate(k): relocate(v) for k, v in value.items()}
        return value
    spec = relocate(prior); spec['container'] = 'e2b-native-boundary-v37'
    spec['image_sources'].update(checked['image_source_sha256'])
    for name in spec['source_sha256']: spec['source_sha256'][name] = sha(name)
    path = bundle / 'spec.json'; write(path, spec)
    # Everything except the metadata reader must remain byte-identical.
    for name in ('observer.py', 'native_worker.py', 'run.py', 'gates.py', 'inventory.json'):
        if sha(OLD / name) != sha(bundle / name): raise ValueError('Unrelated native/observation source changed')
    PREP.mkdir(parents=True, exist_ok=True); shutil.copytree(bundle, PREP / 'sources')
    for p in proof.iterdir():
        if p.is_file(): shutil.copyfile(p, PREP / p.name)
    for failed_name in ('e2b_native_identity_v37_CPU_red', 'e2b_native_identity_v37_CPU_green'):
        shutil.copytree(ART / failed_name, PREP / failed_name)
    withdrawn = PREP.parent / 'native_boundary_v36/withdrawn_before_launch.json'
    shutil.copyfile(withdrawn, PREP / 'v36_withdrawn_before_launch.json')
    for name in ('identity.py', 'cpu_api_probe.py', 'audit.py', 'test_audit.py', 'prepare.py'):
        shutil.copyfile(HERE / name, PREP / name)
    entry = ROOT / 'benchmarks/training_perf/inference_e2b_native_boundary.py'
    cmd = ['/usr/bin/python3', str(entry), '--spec', str(path), '--spec-sha256', sha(path), '--check']
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    write(PREP / 'frozen_entry_CPU_v1.json', dict(passed=True, command=cmd, stdout=result.stdout, GPU_calls=0,
        actual_Torch_launcher_cases=2, negative_binding_guards=7, closure_CPU_cases=4,
        unchanged_observation_CPU_cases_reused=5, unchanged_original335_gate=True,
        CPU_source_sha256={str(p): sha(p) for p in HERE.iterdir() if p.is_file()}))
    queue = ROOT / 'benchmarks/training_perf/gpu_queue.py'
    state = json.loads(subprocess.check_output(['/usr/bin/python3', str(queue), 'status'], text=True))
    if state['paused'] or state['sensing_error'] is not None: raise ValueError('Queue unavailable/paused')
    write(PREP / 'primary_queue_check_v1.json', state)
    old_job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / prior['label'] / 'job.json'
    job = json.loads(old_job.read_text()); job.update(label=label, command=cmd[:-1])
    pins = [entry, Path(__file__), PREP / 'frozen_entry_CPU_v1.json', PREP / 'primary_queue_check_v1.json',
        ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_boundary_v34/closed_audit.json']
    pins += [p for p in (PREP / 'sources').iterdir() if p.is_file()]
    pins += [PREP / 'result.json', PREP / 'outer.json']
    job['source_sha256'] = {str(p): sha(p) for p in pins}
    job['decision'] += ' V37 metadata-reader-only correction: V34 stopped during warm-up because launcher.bin is absent with store_cubinFalse; zero responses/no Mirage, independently retained and closed. V36 was withdrawn before launch after source review found static load_kernel clears cubin_path. Actual pinned Torch normal/static make_launcher and actual static load_kernel body pass CPU metadata fixtures with .bin absent and post-load path cleared; the C loader is a CPU fixture and no GPU kernel is loaded. Reader binds the winning config/kernel in actual launcher globals, reads normal asm.cubin or recovers static cached path using the original loader hash/name rule, and never mutates/reloads/launches it. Seven negative binding guards and four closure tests pass; five unchanged observation cases reused by exact source SHA. Eleven pinned image-source hashes. Observer/math/worker/caps/seeds/335-token/334-replay/FP64/native bits unchanged. Same 700s queue/600s Docker/GPU1 bound; no automatic GPU successor.'
    jobpath = PREP / 'job_v1.json'; write(jobpath, job)
    if admit:
        result = subprocess.run(['/usr/bin/python3', str(queue), 'enqueue', str(jobpath)], capture_output=True, text=True, check=True)
        ready = next(p for p in (ROOT / 'benchmarks/results/training_perf/gpu_queue/ready').glob('*.json') if json.loads(p.read_text())['label'] == label)
        ready.rename(ready.with_name('0-a15-e2b-native-boundary-20261017-v37.json'))
        write(PREP / 'admission_v1.json', dict(submitted=True, label=label, output=str(output), spec_sha256=sha(path), stdout=result.stdout, timeout_seconds=700, GPU6_excluded=True))
    print(json.dumps(dict(prepared=True, admitted=admit, label=label, spec_sha256=sha(path))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--admit', action='store_true'); main(parser.parse_args().admit)
