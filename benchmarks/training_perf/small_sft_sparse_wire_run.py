"""Bounded six-card reservation, sequential byte screens on physical0 and2."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from gpu_queue import UUIDS


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    visible = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert visible == [UUIDS[i] for i in range(6)]
    args.output.mkdir(parents=True,exist_ok=False)
    rows = []
    for device in (0,2):
        folder = args.output/f'gpu{device}'
        command = [sys.executable,str(Path(__file__).with_name('small_sft_sparse_wire_probe.py')),
                   '--capture',str(args.capture),'--output',str(folder)]
        completed = subprocess.run(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':visible[device]},capture_output=True,text=True,timeout=70)
        (args.output/f'gpu{device}.stdout').write_text(completed.stdout)
        (args.output/f'gpu{device}.stderr').write_text(completed.stderr)
        rows.append(dict(device=device,UUID=visible[device],exit_code=completed.returncode))
        assert completed.returncode == 0,completed.stderr[-2500:]
        report = json.loads((folder/'result.json').read_text())
        assert report['passed'] and report['GPU_UUID'] == visible[device]
    size = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())
    assert size < 2**30
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,rows=rows,output_bytes=size),indent=2)+'\n')
