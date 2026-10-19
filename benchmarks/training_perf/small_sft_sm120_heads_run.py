"""Exclusive six-card lease; one bounded SM120 full-VJP head-count screen."""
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
    command = [sys.executable,str(Path(__file__).with_name('small_sft_sm120_heads_probe.py')),
               '--capture',str(args.capture),'--output',str(args.output/'gpu0')]
    result = subprocess.run(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':visible[0]},
                            capture_output=True,text=True,timeout=100)
    (args.output/'gpu0.stdout').write_text(result.stdout)
    (args.output/'gpu0.stderr').write_text(result.stderr)
    if result.returncode:
        raise RuntimeError('SM120 head screen failed: '+result.stderr[-2500:])
    report = json.loads((args.output/'gpu0/result.json').read_text())
    assert report['GPU_UUID'] == visible[0] and report['capability'] == [12,0]
    assert report['current']['group_heads'] == 1 and report['candidate']['group_heads'] == 4
    assert report['candidate']['SM120_head4_query2048']
    assert set(report['cases']) == {'control_before','heads4','control_after'}
    assert all(len(row['event_seconds']) == len(row['wall_seconds']) == 7
               and all(d['finite'] for d in row['native_differences'].values())
               for row in report['cases'].values())
    size = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())
    assert size < 2**30
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,command=command,
        output_bytes=size,scope='OnlySM120head1->4 at originalquery2048, allfullproducts. Sevencontrol/candidate/control event+wall samples/nativegradientdifference. Allsixreserved, only0compute; no model, quality, sustained orMFUclaim.'),indent=2)+'\n')
