"""Exclusive six-board reservation; one bounded current-cache screen on GPU2."""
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
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    args.output.mkdir(parents=True,exist_ok=False)
    command = [sys.executable,str(Path(__file__).with_name('small_sft_source_chunks_probe.py')),
               '--capture',str(args.capture),'--output',str(args.output/'gpu2')]
    child = subprocess.run(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':UUIDS[2]},capture_output=True,text=True,timeout=160)
    (args.output/'stdout').write_text(child.stdout);(args.output/'stderr').write_text(child.stderr)
    assert child.returncode==0,child.stderr[-2500:]
    report = json.loads((args.output/'gpu2/result.json').read_text())
    assert report['GPU_UUID']==UUIDS[2] and set(report['widths'])=={'6144','12288'}
    assert sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file()) < 2**30
    (args.output/'result.json').write_text(json.dumps(dict(analysis_completed=True,scope='Current-cache operation screen only; inspect per-case numerical and cost gates.'),indent=2)+'\n')
