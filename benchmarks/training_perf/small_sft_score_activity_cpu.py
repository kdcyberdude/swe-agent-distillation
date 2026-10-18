"""Queue-bound activity algebra/binding tests, CLI and device-hidden compilation."""
import argparse
import json
from pathlib import Path
import subprocess


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    python = str(root/'benchmarks/.venv/bin/python')
    commands = [
        ['/home/kd/.local/bin/uv','run','--no-project','--python',python,'--with','pytest',
         'python','-m','pytest','-q',str(root/'benchmarks/training_perf/test_small_sft_score_activity.py'),
         '--junitxml',str(output/'pytest.xml'),'-o','cache_dir='+str(output/'pytest-cache')],
        [python,str(root/'benchmarks/training_perf/small_sft_score_activity_probe.py'),'--help'],
        [python,str(root/'benchmarks/results/training_perf/small_sft70_20261016/score_activity_offline_v1.py')],
    ]
    rows = []
    for index,command in enumerate(commands):
        result = subprocess.run(command,capture_output=True,text=True,timeout=150,cwd=root)
        (output/f'command{index}.stdout').write_text(result.stdout)
        (output/f'command{index}.stderr').write_text(result.stderr)
        rows.append(dict(command=command,exit_code=result.returncode))
        print(result.stdout,flush=True)
        if result.returncode:
            raise RuntimeError('Activity CPU gate failed: '+result.stderr[-2500:])
    (output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows),indent=2)+'\n')
