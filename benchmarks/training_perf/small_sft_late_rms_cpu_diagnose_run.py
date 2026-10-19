"""Supply the retained CPU test's pytest dependency in an isolated uv process."""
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
        '--with', 'pytest', 'python', str(Path(__file__).with_name('small_sft_late_rms_cpu_diagnose.py')),
        '--output', str(output/'diagnosis')], capture_output=True, text=True, timeout=45)
    (output/'worker.stdout').write_text(process.stdout)
    (output/'worker.stderr').write_text(process.stderr)
    assert process.returncode == 0, process.stdout+process.stderr
    report = json.loads((output/'diagnosis/result.json').read_text())
    (output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
