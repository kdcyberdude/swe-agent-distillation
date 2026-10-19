"""Exclusive four-case query4096/2048 screen; both architectures and captures."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from gpu_queue import UUIDS


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extension',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert visible==[UUIDS[i] for i in range(6)]
    args.output.mkdir(parents=True,exist_ok=False)
    output = Path(__file__).resolve().parents[1]/'results/training_perf/small_sft70_20261016'
    rows = []
    for device in (2,0):
        for name,capture in [('dense',output/'global-attention'),
                             ('sparse',output/'sparse-global34-capture-v1/capture-global34')]:
            label = f'GPU{device}-{name}'
            command = [sys.executable,str(Path(__file__).with_name('small_sft_query4096_probe.py')),
                '--capture',str(capture),'--extension',str(args.extension),'--output',str(args.output/label)]
            child = subprocess.run(command,capture_output=True,text=True,timeout=90,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':visible[device]})
            for suffix,value in [('stdout',child.stdout),('stderr',child.stderr)]:
                (args.output/(label+'.'+suffix)).write_text(value)
            rows.append(dict(device=device,capture=name,exit_code=child.returncode,command=command))
            (args.output/'partial.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
            assert child.returncode==0,child.stderr[-4000:]
            assert json.loads((args.output/label/'result.json').read_text())['passed']
    assert sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())<=128*2**20
    (args.output/'result.json').write_text(json.dumps(dict(completed=True,rows=rows,
        scope='Complete-VJP native-difference and event/wall brackets only, two actualT32212 captures on SM89/SM120, original12GiB combined operation memory bound. No FP32/model/quality/sustained/MFU qualification.'),indent=2)+'\n')
