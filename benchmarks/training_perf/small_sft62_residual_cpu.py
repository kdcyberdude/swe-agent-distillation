"""Fresh CPU proofs for the prepared residual/RMS experiment after cleanup."""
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
    tests = ['test_small_sft_residual_rms.py', 'test_small_sft_residual_rms_binding.py',
        'test_small_sft_residual_rms_capture.py', 'test_small_sft_residual_rms_device.py']
    command = ['/home/kd/.local/bin/uv', '--cache-dir', str(a.output/'uv-cache'), 'run',
        '--no-project', '--python', sys.executable, '--with', 'pytest', 'python', '-m', 'pytest',
        '-q', *[str(folder/name) for name in tests], '--junitxml', str(a.output/'pytest.xml'),
        '-o', 'cache_dir='+str(a.output/'pytest-cache')]
    with (a.output/'pytest.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=45, check=True,
            cwd=folder.parents[1])
    (a.output/'result.json').write_text(json.dumps(dict(passed=True, GPU_calls=0,
        scope='Original rounding, checkpoint branches, root fanout, source ownership and numerical-capture tests only'), indent=2)+'\n')
