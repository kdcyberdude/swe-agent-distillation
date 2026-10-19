"""Bounded source regression followed by no-CUDA actual-geometry resource proof."""
import argparse
import json
from pathlib import Path
import subprocess


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fit-shared-memory',action='store_true')
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    commands = [
        ['/home/kd/.local/bin/uv','run','--no-project','--python',str(root/'benchmarks/.venv/bin/python'),
         '--with','pytest','python','-m','pytest','-q',str(root/'benchmarks/training_perf/test_small_sft_query_resident_forward.py'),
         '--junitxml',str(output/'pytest.xml'),'-o','cache_dir='+str(output/'pytest-cache')],
        [str(root/'benchmarks/.venv/bin/python'),str(root/'benchmarks/results/training_perf/small_sft70_20261016'/
            ('query_resident_forward_fit_offline_v2.py' if args.fit_shared_memory else 'query_resident_forward_offline_v1.py'))],
    ]
    rows = []
    for index,command in enumerate(commands):
        result = subprocess.run(command,capture_output=True,text=True,cwd=root,timeout=130)
        (output/f'command{index}.stdout').write_text(result.stdout)
        (output/f'command{index}.stderr').write_text(result.stderr)
        rows.append(dict(command=command,exit_code=result.returncode))
        print(result.stdout,flush=True)
        if result.returncode:
            raise RuntimeError('Retained-query CPU prerequisite failed: '+result.stderr[-2500:])
    (output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows),indent=2)+'\n')
