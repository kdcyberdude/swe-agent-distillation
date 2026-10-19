"""Check both inherited command parsers without CUDA before operation admission."""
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
    rows = []
    for name in ('small_sft_gluon_shared_query_probe.py','small_sft_gluon_shared_query_run.py'):
        command = [sys.executable,str(Path(__file__).with_name(name)),'--help']
        result = subprocess.run(command,capture_output=True,text=True,timeout=15)
        (args.output/(name+'.stdout')).write_text(result.stdout)
        (args.output/(name+'.stderr')).write_text(result.stderr)
        rows.append(dict(command=command,exit_code=result.returncode))
        assert result.returncode==0,result.stderr
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows),indent=2)+'\n')
