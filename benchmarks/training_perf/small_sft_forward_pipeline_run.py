"""Exclusive six-card lease; bounded original-shape screens on physical0 and2."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from gpu_queue import UUIDS


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert visible == [UUIDS[i] for i in range(6)]
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for device in (0,2):
        folder = args.output/f'gpu{device}'
        command = [sys.executable,str(Path(__file__).with_name('small_sft_forward_pipeline_probe.py')),
                   '--capture',str(args.capture),'--output',str(folder)]
        result = subprocess.run(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':visible[device]},
                                capture_output=True,text=True,timeout=100)
        (args.output/f'gpu{device}.stdout').write_text(result.stdout)
        (args.output/f'gpu{device}.stderr').write_text(result.stderr)
        rows.append(dict(device=device,UUID=visible[device],command=command,exit_code=result.returncode))
        if result.returncode:
            raise RuntimeError('Forward screen failed: '+result.stderr[-2500:])
        report = json.loads((folder/'result.json').read_text())
        assert report['GPU_UUID'] == visible[device]
        assert set(report['cases']) == {'control_before','inner2','control_after'}
        assert all(not row.get('failed') and row['finite'] and len(row['seconds'])==5
                   for row in report['cases'].values())
    size = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())
    assert size < 2**30
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,rows=rows,output_bytes=size,
        scope='Same retained full natural32K capture, original loop geometry/precision, native-before/candidate/native-after5samples percard; allsixGPUreserved, only0/2compute. Native-difference and operation cost only, not full FP32 gradient qualification, model speed, quality or MFU.'),indent=2)+'\n')
