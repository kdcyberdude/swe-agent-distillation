"""Bounded CPU admission of actual current-cache NVTX scopes and binary policy."""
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
    folder = Path(__file__).parent
    root = folder.parents[1]
    command = ['/home/kd/.local/bin/uv', '--cache-dir', str(a.output/'uv-cache'), 'run',
        '--no-project', '--python', sys.executable, '--with', 'pytest', 'python', '-m', 'pytest',
        '-q', str(folder/'test_small_sft62_static_replay_quality.py'),
        '--junitxml', str(a.output/'pytest.xml'), '-o', 'cache_dir='+str(a.output/'pytest-cache')]
    with (a.output/'pytest.log').open('x') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=45,
            cwd=root, env=dict(os.environ, PYTHONPATH=str(root)+os.pathsep+str(folder)))
    if result.returncode:
        raise RuntimeError((a.output/'pytest.log').read_text())
    (a.output/'result.json').write_text(json.dumps(dict(passed=True, GPU_calls=0,
        scope='Prepared static replay matched17 producer exact source inverse and required full18warm-plus-real-update support evidence rejection cases. Original both-seed/native-current/heldout/energy/RAM-state contracts unchanged; no GPU calls or new quality/performance claim'), indent=2)+'\n')
