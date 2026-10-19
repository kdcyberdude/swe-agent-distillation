"""Bounded CPU admission; no GPU sensing or contexts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    command = ['/home/kd/.local/bin/uv', '--cache-dir', str(a.output/'uv-cache'),
        'run', '--no-project', '--python', sys.executable,
        '--with', 'pytest', 'python', '-m', 'pytest', '-q', str(Path(__file__).with_name('test_small_sft62_sustained.py')),
        str(Path(__file__).with_name('test_small_sft62_ram_quality.py')),
        str(Path(__file__).with_name('test_small_sft_compressed_mlp_scratch.py')),
        str(Path(__file__).with_name('test_small_sft_compressed_mlp_scratch_model.py')),
        str(Path(__file__).with_name('test_small_sft_compressible_binding.py')),
        '--junitxml', str(a.output/'pytest.xml'), '-o', 'cache_dir='+str(a.output/'pytest-cache')]
    with (a.output/'pytest.log').open('x') as log:
        result = subprocess.run(command, cwd=root, timeout=70, stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONPATH=str(root)+os.pathsep+str(Path(__file__).parent)))
    if result.returncode:
        raise RuntimeError((a.output/'pytest.log').read_text())
    import small_sft_compressible
    small_sft_compressible.build(a.output/'extension')
    (a.output/'result.json').write_text(json.dumps(dict(passed=True, GPU_calls=0,
        scope='Exact recipe/observer source seams, original readout with missing counters,400finite hashes, RAM-only update17, writer ownership and no binary files'), indent=2)+'\n')
