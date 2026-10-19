"""Bounded label regressions and grouped-cost replay after the strict readout."""
import argparse
import json
import os
from pathlib import Path
import subprocess


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    artifacts = root/'benchmarks/results/training_perf/small_sft70_20261016'
    commands = [
        ['/home/kd/.local/bin/uv','run','--no-project','--python',str(root/'benchmarks/.venv/bin/python'),
         '--with','pytest','python','-m','pytest','-q',str(root/'benchmarks/training_perf/test_small_sft_operator_shapes_costs.py'),
         '--junitxml',str(output/'pytest.xml'),'-o','cache_dir='+str(output/'pytest-cache')],
        [str(root/'benchmarks/.venv/bin/python'),str(root/'benchmarks/training_perf/small_sft_operator_shapes_costs.py'),
         '--stats',str(artifacts/'operator-shapes-nsys-stats-v1'),
         '--summary',str(artifacts/'operator_shapes_nsys_summary_v1.json'),
         '--output',str(artifacts/'operator_shapes_costs_v1.json')],
    ]
    rows = []
    for i,command in enumerate(commands):
        result = subprocess.run(command,capture_output=True,text=True,timeout=45,cwd=root,
            env=dict(os.environ,PYTHONPATH=str(root/'benchmarks/training_perf')+os.pathsep+str(root)))
        (output/f'command{i}.stdout').write_text(result.stdout)
        (output/f'command{i}.stderr').write_text(result.stderr)
        rows.append(dict(command=command,exit_code=result.returncode))
        assert result.returncode==0,result.stdout[-2000:]+result.stderr[-2000:]
    (output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows,
        scope='Four captured-format grouping regressions plus exact original activity/phase/window/shape-coverage replay. Private globals only; no source-pinned reader mutation, GPU work or MFU claim.'),indent=2)+'\n')
