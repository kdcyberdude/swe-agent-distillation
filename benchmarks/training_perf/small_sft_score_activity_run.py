"""Exclusive six-card lease; bounded full-VJP screens on physical0 and2."""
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
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert visible == [UUIDS[i] for i in range(6)]
    args.output.mkdir(parents=True,exist_ok=False)
    rows = []
    for device in (0,2):
        folder = args.output/f'gpu{device}'
        command = [sys.executable,str(Path(__file__).with_name('small_sft_score_activity_probe.py')),
                   '--capture',str(args.capture),'--output',str(folder)]
        result = subprocess.run(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':visible[device]},
                                capture_output=True,text=True,timeout=100)
        (args.output/f'gpu{device}.stdout').write_text(result.stdout)
        (args.output/f'gpu{device}.stderr').write_text(result.stderr)
        rows.append(dict(device=device,UUID=visible[device],command=command,exit_code=result.returncode))
        if result.returncode:
            raise RuntimeError('Activity VJP screen failed: '+result.stderr[-2500:])
        report = json.loads((folder/'result.json').read_text())
        assert report['GPU_UUID'] == visible[device]
        assert report['candidate']['activity_prepass']
        assert set(report['cases']) == {'control_before','activity','control_after'}
        assert all(len(row['event_seconds']) == len(row['wall_seconds']) == 7
                   and all(d['finite'] for d in row['native_differences'].values())
                   for row in report['cases'].values())
    size = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())
    assert size < 2**30
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,rows=rows,output_bytes=size,
        scope='Retained actual32K inputs, current complete full-VJP/native differences and seven control/candidate/control event+wall samples eachcard. Allsix held, only0/2compute sequentially. Not full FP32, model speed, quality or MFU.'),indent=2)+'\n')
