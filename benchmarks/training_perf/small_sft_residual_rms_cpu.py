"""Bounded CPU branch/alias tests for the component-only residual RMS proposal."""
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
    command = ['/home/kd/.local/bin/uv','run','--no-project','--python',str(root/'benchmarks/.venv/bin/python'),
        '--with','pytest','python','-m','pytest','-q',str(root/'benchmarks/training_perf/test_small_sft_residual_rms.py'),
        '--junitxml',str(output/'pytest.xml'),'-o','cache_dir='+str(output/'pytest-cache')]
    result = subprocess.run(command,capture_output=True,text=True,timeout=55,cwd=root,
        env=dict(os.environ,PYTHONPATH=str(root/'benchmarks/training_perf')+os.pathsep+str(root)))
    (output/'stdout').write_text(result.stdout)
    (output/'stderr').write_text(result.stderr)
    assert result.returncode==0,result.stdout[-2000:]+result.stderr[-2000:]
    (output/'result.json').write_text(json.dumps(dict(passed=True,command=command,
        scope='CPU graph/alias/unused-branch/noncontiguous-gradient/checkpoint tests with mock arithmetic. No GPU numerical, cost or model qualification.'),indent=2)+'\n')
