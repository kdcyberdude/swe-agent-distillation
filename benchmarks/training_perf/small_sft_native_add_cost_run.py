"""Exclusive six-board native-add bracket, two architectures and input placements."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from gpu_queue import UUIDS


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--selector-library',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert visible==[UUIDS[i] for i in range(6)]
    args.output.mkdir(parents=True,exist_ok=False)
    rows = []
    for device in (0,2):
        for placement in ('native-inputs','left-compressed'):
            label = f'gpu{device}-{placement}'
            command = [sys.executable,str(Path(__file__).with_name('small_sft_native_add_cost_probe.py')),
                '--capture',str(args.capture),'--library',str(args.library),
                '--selector-library',str(args.selector_library),'--placement',placement,
                '--output',str(args.output/label)]
            run = subprocess.run(command,capture_output=True,text=True,timeout=60,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':visible[device]})
            (args.output/(label+'.stdout')).write_text(run.stdout)
            (args.output/(label+'.stderr')).write_text(run.stderr)
            rows.append(dict(device=device,placement=placement,exit_code=run.returncode,command=command))
            (args.output/'partial.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
            assert run.returncode==0,run.stderr[-4000:]
    (args.output/'result.json').write_text(json.dumps(dict(completed=True,rows=rows),indent=2)+'\n')
