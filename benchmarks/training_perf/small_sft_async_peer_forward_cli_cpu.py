"""Retry only the failed CLI smoke using the existing extension; no GPU work."""
import argparse
import json
from pathlib import Path
import subprocess
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
output=parser.parse_args().output
output.mkdir(parents=True,exist_ok=False)
R=Path('/home/kd/Desktop/proj/gemma_swe')
command=[str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/small_sft_async_peer_forward_run.py'),'--output',str(output/'cli'),'--compressible-extension',str(R/'benchmarks/results/training_perf/small_sft70_20261016/compressible-build-v1/small_sft_compressible_ext.cpython-312-x86_64-linux-gnu.so'),'--help']
result=subprocess.run(command,capture_output=True,text=True,timeout=45,cwd=R)
(output/'stdout').write_text(result.stdout);(output/'stderr').write_text(result.stderr)
(output/'result.json').write_text(json.dumps(dict(passed=result.returncode==0,command=command,exit_code=result.returncode),indent=2)+'\n')
print(result.stdout,flush=True)
if result.returncode:raise RuntimeError(result.stderr[-3000:])
