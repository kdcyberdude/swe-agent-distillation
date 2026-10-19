"""Bounded CPU regression batch for sparse late replay output storage."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    process = subprocess.run(['/home/kd/.local/bin/uv', 'run', '--no-project', '--python', sys.executable,
        '--with', 'pytest', 'python', '-m', 'pytest', '-q',
        str(Path(__file__).with_name('test_small_sft_late_outputs.py')),
        '--junitxml', str(output/'pytest.xml'), '-o', 'cache_dir='+str(output/'pytest-cache')],
        capture_output=True, text=True, timeout=45)
    (output/'tests.stdout').write_text(process.stdout)
    (output/'tests.stderr').write_text(process.stderr)
    assert process.returncode == 0, process.stdout+process.stderr
    (output/'result.json').write_text(json.dumps(dict(passed=True,
        scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '
              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'), indent=2)+'\n')
