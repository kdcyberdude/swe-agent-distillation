"""Run the bounded trace-join regression before reading the completed profile."""
import argparse
import json
from pathlib import Path
import subprocess


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    commands = [
        ['/home/kd/.local/bin/uv', 'run', '--no-project', '--python',
         str(root/'benchmarks/.venv/bin/python'), '--with', 'pytest', 'python', '-m',
         'pytest', '-q', str(root/'benchmarks/training_perf/test_small_sft_head_pair_timeline.py'),
         '--junitxml', str(args.output/'pytest.xml'), '-o', 'cache_dir='+str(args.output/'pytest-cache')],
        [str(root/'benchmarks/.venv/bin/python'), str(root/'benchmarks/training_perf/small_sft_head_pair_timeline.py'),
         '--profile', str(args.profile), '--output', str(args.output/'timeline.json')],
    ]
    for index, command in enumerate(commands):
        result = subprocess.run(command, capture_output=True, text=True, cwd=root, timeout=90)
        (args.output/f'command{index}.stdout').write_text(result.stdout)
        (args.output/f'command{index}.stderr').write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(result.stdout[-2000:]+result.stderr[-2000:])
    (args.output/'result.json').write_text(json.dumps(dict(passed=True, commands=commands), indent=2)+'\n')
    print('Trace-join regression and diagnostic readout passed', flush=True)
