"""Freeze floor-aware policy and run CPU checks before operation admission."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import screen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
REC = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016'
PREP = REC / 'preparation/mpk_cpu/e2b/compiled_gelu_rounding_v51'
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def checked(command, env):
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=45)
    if result.returncode:
        raise ValueError(result.stderr)
    return dict(command=command, returncode=0, stdout=result.stdout, stderr=result.stderr)


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '':
        raise ValueError('CPU-only preparation')
    bundle = screen.ART / 'e2b_compiled_gelu_rounding_candidate_v51'
    proof = screen.ART / 'e2b_compiled_gelu_rounding_CPU_v51'
    proof.mkdir(exist_ok=False)
    bundle.mkdir(exist_ok=False)
    sources = sorted(p for p in HERE.iterdir() if p.is_file())
    pins = {str(p): screen.sha(p) for p in sources}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    tests = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(HERE), '-p', 'test_*.py', '-v']
    write(proof / 'tests.json', checked(tests, env))
    for name in ('screen.py', 'outer.py'):
        shutil.copyfile(HERE / name, bundle / name)
    native = screen.NATIVE_RECORDS
    floor = PREP / 'native_preflight.json'
    policy = PREP / 'numerical_policy.json'
    names = [bundle / 'screen.py', bundle / 'outer.py', native / 'closed_audit.json',
        native / 'retention.json', native / 'generation/outputs.jsonl', native / 'generation/bindings.json',
        screen.NATIVE_PAYLOAD, policy, screen.SOURCE.parent / 'sealed_manifest.json',
        screen.ART / 'runtime_dependencies_v2/manifest.json']
    spec = dict(schema='e2b-two-compiled-gelu/v51', label='adk-e2b-compiled-gelu-rounding-20261017-v51',
        uuid=screen.UUID, source=str(screen.SOURCE), output=str(screen.ART / 'e2b_compiled_gelu_rounding_v51/generation'),
        native_audit=str(native / 'closed_audit.json'), native_capture_payload=str(screen.NATIVE_PAYLOAD),
        native_floor=str(floor), policy_receipt=str(policy), numerical_policy=screen.POLICY,
        dependency_manifest=str(screen.ART / 'runtime_dependencies_v2/manifest.json'),
        dependencies=str(screen.ART / 'runtime_dependencies_v2/python_deps'),
        relative_l2_limit=.01, max_rounding_excess_over_rms_limit=.1, native_BF16_bits_required=True,
        source_sha256={str(p): screen.sha(p) for p in names})
    values, history, _ = screen.read_capture(spec)
    floors = {str(layer): screen.compare(values[f'layer{layer}.gelu_output']['value'],
        values[f'layer{layer}.gelu_output']['value'], values[f'layer{layer}.gate_output']['value']) for layer, _ in screen.LAYERS}
    passed = all(row['passed'] for row in floors.values())
    write(floor, dict(passed=passed, policy=screen.POLICY, relative_l2_limit=.01,
        max_rounding_excess_over_rms_limit=.1, native_BF16_bits_required=True,
        payload_sha256=screen.sha(screen.NATIVE_PAYLOAD), results=floors, CUDA_calls=0,
        operation_qualified=False, original_absolute_policy_passed=False, history_tokens=len(history)))
    if not passed:
        raise ValueError('Native preflight failed')
    spec['source_sha256'][str(floor)] = screen.sha(floor)
    path = bundle / 'spec.json'
    write(path, spec)
    entry = ROOT / 'benchmarks/training_perf/inference_e2b_compiled_gelu.py'
    command = [sys.executable, '-B', str(entry), '--spec', str(path), '--spec-sha256', screen.sha(path), '--check']
    write(proof / 'host_entry.json', checked(command, env))
    mounts = [bundle, native, screen.NATIVE_PAYLOAD, PREP, screen.SOURCE.parent,
        Path(spec['dependencies']).parent]
    mounts += [(screen.SOURCE / 'deps' / name).resolve() for name in ('cutlass', 'json', 'z3')]
    image = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '1', '--cpuset-cpus', '31', '--memory', '4g',
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'OMP_NUM_THREADS=1', '-e', 'PYTHONDONTWRITEBYTECODE=1']
    for source in mounts:
        image += ['--mount', f'type=bind,source={source},target={source},readonly']
    image += ['--entrypoint', '/usr/bin/python3', IMAGE, '-B', str(bundle / 'screen.py')] + command[3:]
    write(proof / 'image_native_preflight.json', checked(image, env))
    if pins != {str(p): screen.sha(p) for p in sources}:
        raise ValueError('Source changed during CPU preparation')
    write(proof / 'result.json', dict(passed=True, CPU_cases=9, source_sha256=pins,
        native_preflight=floors, policy=screen.POLICY, CUDA_calls=0, Mirage_GPU_runs=0,
        operation_qualified=False, full_model_qualified=False, speed_qualified=False))
    shutil.copytree(proof, PREP / 'CPU')
    shutil.copytree(bundle, PREP / 'bundle')
    shutil.copytree(screen.ART / 'e2b_compiled_gelu_rounding_CPU_red_v51', PREP / 'CPU_before_fix')
    print(json.dumps(dict(passed=True, CPU_cases=9, image_preflight_passed=True,
        spec=str(path), spec_sha256=screen.sha(path), Mirage_GPU_runs=0)))


if __name__ == '__main__':
    main()
