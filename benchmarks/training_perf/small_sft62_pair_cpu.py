"""Bounded CPU transport/seed admission before fresh matched17 quality jobs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    folder = Path(__file__).parent
    command = ['/home/kd/.local/bin/uv', '--cache-dir', str(a.output/'uv-cache'), 'run',
        '--no-project', '--python', sys.executable, '--with', 'pytest', 'python', '-m', 'pytest',
        '-q', str(folder/'test_small_sft62_state_channel.py'), '--junitxml', str(a.output/'pytest.xml'),
        '-o', 'cache_dir='+str(a.output/'pytest-cache')]
    with (a.output/'pytest.log').open('x') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=45,
            cwd=root, env=dict(os.environ, PYTHONPATH=str(root)+os.pathsep+str(folder)))
    if result.returncode:
        raise RuntimeError((a.output/'pytest.log').read_text())
    (a.output/'result.json').write_text(json.dumps(dict(passed=True, GPU_calls=0,
        scope='Real anonymous FD transfer/lifetime, seals400hash metadata join, wrongproducer rejection and exactseed7/11source composition; no training or quality claim'), indent=2)+'\n')
