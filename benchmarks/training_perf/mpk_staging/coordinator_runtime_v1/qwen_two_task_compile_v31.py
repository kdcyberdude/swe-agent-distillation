"""CPU-only exact two-task worker compilation; never loads generated modules."""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
RECIPE = Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/mpk_staging/qwen/compile_integration_v10')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=int, choices=(89, 120), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = ART / 'mpk_cpu_qwen_capture_to_tasks_v24/symbolic_graph_v1/two_tasks.cu'
    generation = json.loads(source.with_name('receipt.json').read_text())
    assert generation['CPU_only'] and not generation['CUDA_initialized']
    assert generation['NEVER_EXECUTE_SYMBOLIC_BINDINGS'] and generation['Task_counts'] == {'128': 1, '129': 1}
    assert generation['generated_sha256'][str(source)] == sha(source)
    sys.path.insert(0, str(RECIPE))
    from derive import derive, config
    torch = importlib.util.find_spec('torch')
    assert torch is not None and 'torch' not in sys.modules
    args.output.mkdir(exist_ok=False)
    binary = args.output / ('qwen_two_tasks_sm' + str(args.target) + '.so')
    command = derive(source, binary, torch.origin, config(args.target))
    command += ['--threads', '1', '-MMD', '-MF', str(binary) + '.d', '-Xptxas=-v', '-L/usr/local/cuda/lib64/stubs']
    start = time.monotonic()
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=90)
        code, stdout, stderr = result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired as error:
        code = 124
        stdout = (error.stdout or b'').decode(errors='replace')
        stderr = (error.stderr or b'').decode(errors='replace')
    (args.output / 'compile.stdout').write_text(stdout)
    (args.output / 'compile.stderr').write_text(stderr)
    receipt = dict(command=command, returncode=code, wall_seconds=time.monotonic()-start,
                   target=args.target, configuration=config(args.target),
                   source_sha256={str(p): sha(p) for p in (Path(__file__), RECIPE/'derive.py', source, source.with_name('receipt.json'))},
                   GPU_execution=False, symbolic_bindings_NEVER_EXECUTE=True, resource_gate_passed=False)
    if code == 0:
        receipt['binary_sha256'] = sha(binary)
        resources = subprocess.run(['/usr/local/cuda/bin/cuobjdump', '--dump-resource-usage', str(binary)], capture_output=True, text=True, timeout=15)
        (args.output / 'resources.stdout').write_text(resources.stdout)
        (args.output / 'resources.stderr').write_text(resources.stderr)
        receipt['resource_dump_returncode'] = resources.returncode
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    raise SystemExit(code)


if __name__ == '__main__':
    main()
