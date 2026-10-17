"""Bounded CPU-only full-model lowering/compile; no GPU successor."""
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
        raise ValueError('CPU-only preparation')
    operation = REC / 'e2b_compiled_gelu_rounding_v51/closed_audit.json'
    assert json.loads(operation.read_text())['exact_native_BF16_elements'] == 18432
    state = REC / 'e2b_native_previous_copy_v45/generation/state/state.json'
    assert sha(state) == 'e6b46ff271a5469064fb595f4278cb06104b2756b7acba068abcd2e9da960cf2'
    sealed = json.loads((SOURCE.parent / 'sealed_manifest.json').read_text())
    assert all(sha(SOURCE / name) == digest for name, digest in sealed['files_sha256'].items())
    sources = sorted(p for p in HERE.iterdir() if p.is_file())
    pins = {str(p): sha(p) for p in sources}
    output = ART / 'e2b_model_gelu_CPU_v52'
    output.mkdir(exist_ok=False)
    (output / 'tmp').mkdir()
    command = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '1', '--cpuset-cpus', '30', '--memory', '8g',
        '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'MAX_JOBS=1',
        '-e', 'TMPDIR=' + str(output / 'tmp'),
        '-e', 'PYTHONPATH=' + str(HERE) + ':' + str(SOURCE / 'python') + ':' + str(ART / 'runtime_dependencies_v2/python_deps')]
    mounts = [SOURCE, HERE, state, operation, ART / 'runtime_dependencies_v2/python_deps', ROOT / 'models/gemma-4-E2B-it/config.json']
    mounts += [(SOURCE / 'deps' / name).resolve() for name in ('cutlass', 'json', 'z3')]
    for path in mounts:
        command += ['--mount', f'type=bind,source={path},target={path},readonly']
    command += ['--mount', f'type=bind,source={output},target={output}', '--entrypoint', '/usr/bin/timeout', IMAGE,
        '--signal=TERM', '--kill-after=10s', '240s', '/usr/bin/python3', '-B', str(HERE / 'codegen_full.py'),
        '--stage', str(SOURCE), '--root', str(ROOT), '--state', str(state), '--output', str(output / 'generated'), '--target', '120']
    write(output / 'admission.json', dict(CPU_only=True, GPU_jobs=0, cost_bound_seconds=240,
        CPU_cores=[30], memory_GiB=8, source_sha256=pins, command=command,
        decision='V51 actual GELU screen passes; integrate mode10 across35 actual layers. Previous full-graph compile used mode6 and fast math. Generate actual registrar metadata and compile the entire precise worker on SM89/120 before live model integration. Symbolic model storage must never execute. No GPU successor.'))
    started = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True, timeout=255)
    (output / 'stdout.txt').write_text(result.stdout)
    (output / 'stderr.txt').write_text(result.stderr)
    write(output / 'outer_receipt.json', dict(returncode=result.returncode, seconds=time.monotonic() - started,
        command=command, source_sha256=pins, GPU_jobs=0, source_changed=pins != {str(p): sha(p) for p in sources}))
    prep = REC / 'preparation/mpk_cpu/e2b/model_gelu_v52'
    prep.mkdir(exist_ok=False)
    for name in ('admission.json', 'stdout.txt', 'stderr.txt', 'outer_receipt.json'):
        shutil.copyfile(output / name, prep / name)
    shutil.copytree(ART / 'e2b_model_gelu_CPU_red_v52', prep / 'CPU_before_fix')
    for source in sources:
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
    assert pins == {str(p): sha(p) for p in sources}
    print(json.dumps(dict(passed=True, full_model_qualified=False, speed_qualified=False, GPU_jobs=0)))


if __name__ == '__main__':
    main()
