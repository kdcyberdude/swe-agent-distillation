"""Bounded graph-join regressions and read-only current-profile attribution."""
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
    helpers = root/'benchmarks/training_perf'
    artifacts = root/'benchmarks/results/training_perf/small_sft70_20261016'
    commands = [
        ['/home/kd/.local/bin/uv','run','--no-project','--python',str(root/'benchmarks/.venv/bin/python'),
         '--with','pytest','python','-m','pytest','-q',str(helpers/'test_small_sft_residual_rms_attribution.py'),
         '--junitxml',str(output/'pytest.xml'),'-o','cache_dir='+str(output/'pytest-cache')],
        [str(root/'benchmarks/.venv/bin/python'),str(helpers/'small_sft_residual_rms_attribution.py'),
         '--stats',str(artifacts/'operator-shapes-nsys-stats-v1'),
         '--summary',str(artifacts/'operator_shapes_costs_v1.json'),
         '--output',str(artifacts/'residual_rms_attribution_v1.json')],
    ]
    rows = []
    for i,command in enumerate(commands):
        result = subprocess.run(command,capture_output=True,text=True,timeout=45,cwd=root,
            env=dict(os.environ,PYTHONPATH=str(helpers)+os.pathsep+str(root)))
        (output/f'command{i}.stdout').write_text(result.stdout)
        (output/f'command{i}.stderr').write_text(result.stderr)
        rows.append(dict(command=command,exit_code=result.returncode))
        assert result.returncode==0,result.stdout[-2000:]+result.stderr[-2000:]
    (output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows,
        scope='Three graph ambiguity/producer/replay parser regressions, then original immutable report replay. No Torch/CUDA import or model/training work.'),indent=2)+'\n')
