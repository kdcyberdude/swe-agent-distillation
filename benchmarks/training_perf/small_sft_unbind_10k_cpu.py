"""Run the bounded CPU gates before the smaller split and key-tile screens."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    python = root/'benchmarks/.venv/bin/python'
    commands = [
        ['/home/kd/.local/bin/uv', 'run', '--no-project', '--python', str(python), '--with', 'pytest',
         'python', '-m', 'pytest', '-q', str(root/'benchmarks/training_perf/test_small_sft_unbind_10k.py'),
         '--junitxml', str(output/'pytest.xml'), '-o', 'cache_dir='+str(output/'pytest-cache')],
        [str(python), str(root/'benchmarks/training_perf/small_sft_unbind_10k_run.py'),
         '--output', str(output/'cli'), '--help'],
        [str(python), str(root/'benchmarks/training_perf/small_sft_forward_columns_probe.py'), '--cpu-check'],
    ]
    rows = []
    for index, command in enumerate(commands):
        result = subprocess.run(command, capture_output=True, text=True, timeout=45, cwd=root)
        (output/f'command{index}.stdout').write_text(result.stdout)
        (output/f'command{index}.stderr').write_text(result.stderr)
        rows.append(dict(command=command, exit_code=result.returncode))
        print(result.stdout, flush=True)
        if result.returncode:
            raise RuntimeError('CPU gate failed: '+result.stderr[-2000:])
    (output/'result.json').write_text(json.dumps(dict(
        passed=True, commands=rows, CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES')),
        indent=2)+'\n')


if __name__ == '__main__':
    main()
