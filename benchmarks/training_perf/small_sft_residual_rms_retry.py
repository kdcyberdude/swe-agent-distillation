"""One bounded experiment: focused CPU tests, GPU screen, counts only if useful."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    helpers = root/'benchmarks/training_perf'
    artifacts = root/'benchmarks/results/training_perf/small_sft70_20261016'
    def run(name,command,timeout):
        result = subprocess.run(command,capture_output=True,text=True,timeout=timeout,cwd=root,
            env=dict(os.environ,PYTHONPATH=str(helpers)+os.pathsep+str(root)))
        (output/(name+'.stdout')).write_text(result.stdout)
        (output/(name+'.stderr')).write_text(result.stderr)
        assert result.returncode==0,result.stdout[-2000:]+result.stderr[-2000:]
    run('tests',['/home/kd/.local/bin/uv','run','--no-project','--python',sys.executable,'--with','pytest',
        'python','-m','pytest','-q',str(helpers/'test_small_sft_residual_rms_device.py'),
        str(helpers/'test_small_sft_residual_rms_attribution.py'),'--junitxml',str(output/'pytest.xml'),
        '-o','cache_dir='+str(output/'pytest-cache')],30)
    run('GPU',[sys.executable,str(helpers/'small_sft_residual_rms_probe.py'),'--output',str(output/'GPU')],150)
    gpu = json.loads((output/'GPU/result.json').read_text())
    assert gpu['passed']
    if gpu['eligible_devices']:
        run('counts',[sys.executable,str(helpers/'small_sft_residual_rms_attribution.py'),
            '--stats',str(artifacts/'operator-shapes-nsys-stats-v1'),
            '--summary',str(artifacts/'operator_shapes_costs_v1.json'),
            '--output',str(output/'counts.json')],45)
    (output/'result.json').write_text(json.dumps(dict(passed=True,eligible_devices=gpu['eligible_devices'],
        count_audit_run=bool(gpu['eligible_devices']),scope='One operation screen; actual operands/model/quality/MFU remain unqualified.'),indent=2)+'\n')
