"""CPU proof of pre-DDP hook order and immutable diagnostic decoder/gradient copies."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    folder = Path(__file__).parent
    command = ['/home/kd/.local/bin/uv', '--cache-dir', str(a.output/'uv-cache'), 'run',
        '--no-project', '--python', sys.executable, '--with', 'pytest', 'python', '-m', 'pytest',
        '-q', str(folder/'test_small_sft62_local_capture.py'),
        '--junitxml', str(a.output/'pytest.xml'), '-o', 'cache_dir='+str(a.output/'pytest-cache')]
    with (a.output/'pytest.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=45,
            cwd=folder.parents[1], check=True)
    (a.output/'result.json').write_text(json.dumps(dict(passed=True, GPU_calls=0,
        scope='Actual Tensor-post-accumulate before Node-post ordering, immutable100local gradient copies,35decoder checkpoint-replay identity and no gradient modification; actual DDP/GPU semantics remain separate'), indent=2)+'\n')
