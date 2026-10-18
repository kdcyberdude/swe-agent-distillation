"""CPU full-product/ownership regressions, then both new CLI checks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    folder = Path(__file__).resolve().parent
    commands = [[
        '/home/kd/.local/bin/uv','run','--no-project','--python',sys.executable,'--with','pytest','python','-m','pytest','-q',
        str(folder/'test_small_sft_compressed_mlp_scratch.py'),'--junitxml',str(args.output/'pytest.xml'),
        '-o','cache_dir='+str(args.output/'pytest-cache')]]
    commands += [[sys.executable,str(folder/name),'--help'] for name in
                 ('small_sft_compressed_mlp_scratch_probe.py','small_sft_compressed_mlp_scratch_run.py')]
    rows = []
    for index,command in enumerate(commands):
        result = subprocess.run(command,capture_output=True,text=True,timeout=35)
        (args.output/f'command{index}.stdout').write_text(result.stdout)
        (args.output/f'command{index}.stderr').write_text(result.stderr)
        rows.append(dict(command=command,exit_code=result.returncode))
        assert result.returncode==0,result.stderr[-4000:]+result.stdout[-4000:]
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows),indent=2)+'\n')
