"""Exclusive six-card lease for sequential bounded wide-MLP VJP screens."""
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
    parser.add_argument('--extension',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert visible==[UUIDS[i] for i in range(6)]
    args.output.mkdir(parents=True,exist_ok=False)
    rows = []
    for device in (0,2):
        folder = args.output/f'gpu{device}'
        command = [sys.executable,str(Path(__file__).with_name('small_sft_compressed_mlp_scratch_probe.py')),
            '--capture',str(args.capture),'--extension',str(args.extension),'--output',str(folder)]
        result = subprocess.run(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':visible[device]},
            capture_output=True,text=True,timeout=130)
        (args.output/f'gpu{device}.stdout').write_text(result.stdout)
        (args.output/f'gpu{device}.stderr').write_text(result.stderr)
        rows.append(dict(device=device,UUID=visible[device],command=command,exit_code=result.returncode))
        assert result.returncode==0,result.stderr[-4000:]
        report = json.loads((folder/'result.json').read_text())
        assert report['GPU_UUID']==visible[device] and set(report['cases'])=={'control_before','compressed','control_after'}
    size = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())
    assert size<2**30
    (args.output/'result.json').write_text(json.dumps(dict(completed=True,rows=rows,output_bytes=size,
        scope='Per-case original FP32 checks/product coverage and timing, not automatic promotion from controller completion. No model/quality/MFU qualification.'),indent=2)+'\n')
