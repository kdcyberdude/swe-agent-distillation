"""Freeze/admit a bounded real-input operation only after native335 closure."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from screen import ART, SOURCE, sha, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
REC = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016'
PREP = REC / 'preparation/mpk_cpu/e2b/compiled_gelu_v38'


def main(admit):
    native = REC / 'e2b_native_boundary_v37'
    audit = json.loads((native / 'closed_audit.json').read_text())
    if not audit['passed'] or not audit['original335_exact']:
        raise ValueError('No operation freeze/admission before independent native335 closure')
    final_CPU_path = ART / 'e2b_compiled_gelu_v38_CPU_final_v1/result.json'
    final_CPU = json.loads(final_CPU_path.read_text())
    if not final_CPU['passed'] or final_CPU['cases'] != 4 or final_CPU['unsupported_constructor_keywords']:
        raise ValueError('Final operation-worker CPU checks must pass')
    for name, digest in final_CPU['source_sha256'].items():
        if sha(name) != digest: raise ValueError('Final CPU-verified source changed')
    resource_path = REC / 'preparation/mpk_cpu/e2b/compiled_gelu_v32/runtime_v33/resource_audit.json'
    resource = json.loads(resource_path.read_text())
    if not (resource['completed'] and resource['actual_registrar_linked'] and resource['actual_precise_compiler_flag']):
        raise ValueError('Actual whole-worker CPU prerequisites required')
    for name, digest in resource['source_sha256'].items():
        if sha(name) != digest: raise ValueError('CPU-compiled runtime source changed')
    if not all(row['launch_memory_budget_passed'] and row['all_reported_spills_zero'] for row in resource['results']):
        raise ValueError('Both original architecture resource audits must pass')
    api = ART / 'compiled_gelu_v38_CPU_attached_v1'
    api_result = json.loads((api / 'generated/result.json').read_text())
    api_outer = json.loads((api / 'outer.json').read_text())
    if not api_result['passed'] or api_outer['returncode'] or api_result['CUDA_calls'] or api_result['actual_attached_Torch_CPU_tensor_owners'] != 4 or api_result['actual_mode10_tasks'] != 2 or sha(HERE / 'api_cpu.py') != api_outer['helper_sha256']:
        raise ValueError('Actual Torch attachment/SM120 CPU host-binding compile must pass')
    bundle = ART / 'e2b_compiled_gelu_candidate_v38'; output = ART / 'e2b_compiled_gelu_v38'
    if bundle.exists() or output.exists(): raise ValueError('New immutable attempt required')
    bundle.mkdir()
    for name in ('screen.py', 'outer.py'): shutil.copyfile(HERE / name, bundle / name)
    shutil.copyfile(api / 'generated/result.json', bundle / 'CPU_attached_result.json')
    shutil.copyfile(api / 'outer.json', bundle / 'CPU_attached_outer.json')
    label = 'adk-e2b-compiled-gelu-20261017-v38'
    sources = [bundle / 'screen.py', bundle / 'outer.py', native / 'closed_audit.json', native / 'retention.json',
        SOURCE.parent / 'sealed_manifest.json', ART / 'runtime_dependencies_v2/manifest.json']
    sources += [native / 'generation' / name for name in ('materialized_BF16.pt', 'native_controls.jsonl', 'bindings.json')]
    sources += [bundle / 'CPU_attached_result.json', bundle / 'CPU_attached_outer.json']
    spec = dict(schema='e2b-two-compiled-gelu/v38', label=label, uuid='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
        source=str(SOURCE), output=str(output / 'generation'), native_audit=str(native / 'closed_audit.json'),
        dependency_manifest=str(ART / 'runtime_dependencies_v2/manifest.json'),
        dependencies=str(ART / 'runtime_dependencies_v2/python_deps'), relative_l2_limit=.01,
        max_error_over_rms_limit=.1, native_BF16_bits_required=True, source_sha256={str(p): sha(p) for p in sources})
    path = bundle / 'spec.json'
    if path.exists(): raise ValueError('Frozen spec already exists')
    write(path, spec)
    entry = ROOT / 'benchmarks/training_perf/inference_e2b_compiled_gelu.py'
    command = ['/usr/bin/python3', str(entry), '--spec', str(path), '--spec-sha256', sha(path)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    PREP.mkdir(exist_ok=False); shutil.copytree(bundle, PREP / 'sources')
    shutil.copyfile(final_CPU_path, PREP / 'final_CPU.json')
    for name in ('prepare.py', 'test_screen.py', 'api_cpu.py', 'README.md'): shutil.copyfile(HERE / name, PREP / name)
    shutil.copytree(api / 'generated', PREP / 'CPU_attached', ignore=shutil.ignore_patterns('*.so'))
    for name, cmd in (('entry_CPU', command + ['--check']),
        ('actual_native_FP64_CPU', [str(ROOT / 'benchmarks/.venv/bin/python'), str(bundle / 'screen.py'), '--spec', str(path), '--spec-sha256', sha(path), '--check'])):
        result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=45)
        write(PREP / (name + '.json'), dict(command=cmd, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr, CUDA_calls=0))
        if result.returncode: raise ValueError('CPU prerequisite failed: ' + name)
    queue = ROOT / 'benchmarks/training_perf/gpu_queue.py'
    state = json.loads(subprocess.check_output(['/usr/bin/python3', str(queue), 'status'], text=True))
    if state['paused'] or state['sensing_error'] is not None: raise ValueError('Queue paused/unavailable')
    write(PREP / 'primary_queue_check.json', state)
    shutil.copyfile(resource_path, PREP / 'prior_resource_audit.json')
    pins = [entry, Path(__file__), native / 'closed_audit.json', native / 'retention.json']
    pins += [p for p in PREP.rglob('*') if p.is_file()]
    job = dict(label=label, kind='diagnostic', gpus=[1], cpu_threads=6, worker_threads=1,
        max_ram_gib=12, timeout_seconds=240, command=command, source_sha256={str(p): sha(p) for p in pins},
        decision='Two real compiled-native GELU mode10 operations only, widths6144/12288 on the unchanged original335 final decode capture. Independent native closure and native FP64 floors must pass before admission. Preserve actual represented BF16 inputs, exact native output bits and independent FP64 limits .01/.1. Sealed runtime33 real registrar/whole-worker builds and both architecture resource audits reused unchanged; original symbolic bindings never executed. Four focused numerical/admission regressions pass. Actual Torch tensor attachment and ownership plus two-operation SM120 host-binding compile pass CPU fixtures without CUDA; those CPU-address bindings must never execute. Actual new runtime attaches real GPU tensors, precise compiler flag/noFastMath, 4 workers/4 local schedulers and two positive paired task125 trace events. No model/quality/throughput/MFU promotion or automatic GPU successor. GPU1 only, Docker4CPU8GiB180s, queue6CPU12GiB240s; GPU6 excluded.')
    jobpath = PREP / 'job.json'; write(jobpath, job)
    if admit:
        result = subprocess.run(['/usr/bin/python3', str(queue), 'enqueue', str(jobpath)], capture_output=True, text=True, check=True)
        ready = next(p for p in (ROOT / 'benchmarks/results/training_perf/gpu_queue/ready').glob('*.json') if json.loads(p.read_text())['label'] == label)
        ready.rename(ready.with_name('0-a15-e2b-compiled-gelu-20261017-v38.json'))
        write(PREP / 'admission.json', dict(submitted=True, label=label, spec_sha256=sha(path), stdout=result.stdout))
    print(json.dumps(dict(prepared=True, admitted=admit, label=label, spec_sha256=sha(path))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--admit', action='store_true'); main(parser.parse_args().admit)
