"""Preserve V52, build the corrected signed-parameter audit in a fresh bundle."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from compile_full import sha, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
REC = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016'
SOURCE = ART / 'compiled_gelu_runtime_v33/source'
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '':
        raise ValueError('CPU-only build')
    previous = ART / 'e2b_model_gelu_CPU_v52'
    assert json.loads((previous / 'generated/receipt.json').read_text())['emitted_task_nodes'] == 909
    assert json.loads((previous / 'outer_receipt.json').read_text())['returncode'] == 1
    assert 'KeyError: 0' in (previous / 'stderr.txt').read_text()
    bundle = ART / 'e2b_model_gelu_build_candidate_v54'
    output = ART / 'e2b_model_gelu_CPU_v54'
    bundle.mkdir(exist_ok=False)
    output.mkdir(exist_ok=False)
    (output / 'tmp').mkdir()
    model = HERE.parent / 'model_gelu_v52'
    for name in ('decode_graph_v3.py', 'lowerer.py', 'codegen_full.py'):
        shutil.copyfile(model / name, bundle / name)
    shutil.copyfile(HERE / 'compile_full.py', bundle / 'compile_full.py')
    pins = {str(p): sha(p) for p in list(HERE.iterdir()) + list(bundle.iterdir()) if p.is_file()}
    state = REC / 'e2b_native_previous_copy_v45/generation/state/state.json'
    command = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '1', '--cpuset-cpus', '30', '--memory', '8g',
        '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'MAX_JOBS=1',
        '-e', 'TMPDIR=' + str(output / 'tmp'),
        '-e', 'PYTHONPATH=' + str(bundle) + ':' + str(SOURCE / 'python') + ':' + str(ART / 'runtime_dependencies_v2/python_deps')]
    mounts = [SOURCE, bundle, state, ART / 'runtime_dependencies_v2/python_deps', ROOT / 'models/gemma-4-E2B-it/config.json']
    mounts += [(SOURCE / 'deps' / name).resolve() for name in ('cutlass', 'json', 'z3')]
    for path in mounts:
        command += ['--mount', f'type=bind,source={path},target={path},readonly']
    command += ['--mount', f'type=bind,source={output},target={output}', '--entrypoint', '/usr/bin/timeout', IMAGE,
        '--signal=TERM', '--kill-after=10s', '240s', '/usr/bin/python3', '-B', str(bundle / 'codegen_full.py'),
        '--stage', str(SOURCE), '--root', str(ROOT), '--state', str(state), '--output', str(output / 'generated'), '--target', '120']
    write(output / 'admission.json', dict(CPU_only=True, GPU_jobs=0, cost_bound_seconds=240,
        CPU_cores=[30], memory_GiB=8, command=command, source_sha256=pins,
        decision='V52 full graph emitted successfully but unsigned-only audit parser failed before nvcc. Accept actual signed lookup parameters, preserve failed source/receipt, repeat complete codegen/compile to verify repaired audit against genuine registrar output. No arithmetic or GPU admission change.'))
    started = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True, timeout=255)
    (output / 'stdout.txt').write_text(result.stdout)
    (output / 'stderr.txt').write_text(result.stderr)
    write(output / 'outer_receipt.json', dict(returncode=result.returncode, seconds=time.monotonic() - started,
        command=command, source_sha256=pins, GPU_jobs=0))
    prep = REC / 'preparation/mpk_cpu/e2b/model_gelu_compile_v54'
    prep.mkdir(exist_ok=False)
    shutil.copytree(bundle, prep / 'sources')
    for name in ('admission.json', 'stdout.txt', 'stderr.txt', 'outer_receipt.json'):
        shutil.copyfile(output / name, prep / name)
    for source in HERE.iterdir():
        if source.is_file():
            shutil.copyfile(source, prep / source.name)
    for name in ('receipt.json', 'compile_receipt.json', 'sm89.stdout', 'sm89.stderr', 'sm89.resources',
        'sm120.stdout', 'sm120.stderr', 'sm120.resources'):
        path = output / 'generated' / name
        if path.exists():
            shutil.copyfile(path, prep / name)
    print(result.stdout[-5000:], end='')
    if result.returncode:
        print(result.stderr[-5000:])
        raise SystemExit(result.returncode)
    assert all(sha(path) == digest for path, digest in pins.items())
    print(json.dumps(dict(passed=True, full_model_qualified=False, speed_qualified=False, GPU_jobs=0)))


if __name__ == '__main__':
    main()
