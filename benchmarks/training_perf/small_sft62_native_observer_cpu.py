"""CPU witness/state proof and native-thread query extension build; no CUDA calls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--existing-extension', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    folder = Path(__file__).parent
    command = ['/home/kd/.local/bin/uv', '--cache-dir', str(a.output/'uv-cache'), 'run',
        '--no-project', '--python', sys.executable, '--with', 'pytest', 'python', '-m', 'pytest',
        '-q', str(folder/'test_small_sft62_native_observer.py'), '--junitxml', str(a.output/'pytest.xml'),
        '-o', 'cache_dir='+str(a.output/'pytest-cache')]
    with (a.output/'pytest.log').open('x') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=45,
            cwd=root, env=dict(os.environ, PYTHONPATH=str(root)+os.pathsep+str(folder)))
    if result.returncode:
        raise RuntimeError((a.output/'pytest.log').read_text())
    import small_sft62_native_completion as native
    if a.existing_extension:
        module = native.load(a.existing_extension)
        before = time.monotonic_ns()
        actual = module.clock_ns()
        after = time.monotonic_ns()
        if not before <= actual <= after:
            raise ValueError('Native clock differs from Python CLOCK_MONOTONIC')
        report = dict(extension=str(a.existing_extension), clock_bracket_verified=True)
    else:
        report = native.build(a.output/'extension')
    (a.output/'result.json').write_text(json.dumps(dict(passed=True, GPU_calls=0,
        clock_bracket_verified=report['clock_bracket_verified'], extension=report['extension'],
        scope='CPU state/error/lifetime/unknown witness semantics and compiled nativeCLOCK_MONOTONIC equivalence. Actual CUDA event semantics, integration and performance remain separate.'), indent=2)+'\n')
