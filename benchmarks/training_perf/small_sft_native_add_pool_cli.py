"""Complete the selective allocation probe parser before GPU admission."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    command = [sys.executable,str(Path(__file__).with_name('small_sft_native_add_pool_probe.py')),'--help']
    run = subprocess.run(command,capture_output=True,text=True,timeout=15)
    (args.output/'stdout').write_text(run.stdout)
    (args.output/'stderr').write_text(run.stderr)
    assert run.returncode==0,run.stderr
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,command=command))+'\n')
