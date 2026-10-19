"""Bounded six-rank transport-only screen; no model/VJP work is credited."""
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
    command = [sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=6',
               str(Path(__file__).with_name('small_sft_sparse_wire_transport_probe.py')),
               '--capture',str(args.capture),'--output',str(args.output)]
    child = subprocess.run(command,capture_output=True,text=True,timeout=180)
    (args.output/'stdout').write_text(child.stdout);(args.output/'stderr').write_text(child.stderr)
    assert child.returncode == 0,child.stderr[-2500:]
    for rank in range(6):
        report = json.loads((args.output/f'rank{rank}.json').read_text())
        assert report['passed'] and report['GPU_UUID'] == UUIDS[rank]
        assert all(len(row['wall_seconds'])==7 and len(row['event_seconds'])==7 for row in report['cases'].values())
    size = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())
    assert size < 2**30
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,output_bytes=size,scope='Transport component only; no model or MFU claim.'),indent=2)+'\n')
