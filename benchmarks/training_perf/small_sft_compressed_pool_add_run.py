"""Exclusive lease for sequential 5090 and 4090 native-add cost brackets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from gpu_queue import UUIDS


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    assert visible==[UUIDS[i] for i in range(6)]
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for device in (0,2):
        command = [sys.executable, str(Path(__file__).with_name('small_sft_compressed_pool_add_probe.py')),
                   '--capture', str(args.capture), '--library', str(args.library),
                   '--output', str(args.output/f'gpu{device}')]
        result = subprocess.run(command, env={**os.environ, 'CUDA_VISIBLE_DEVICES':visible[device]},
                                capture_output=True, text=True, timeout=60)
        (args.output/f'gpu{device}.stdout').write_text(result.stdout)
        (args.output/f'gpu{device}.stderr').write_text(result.stderr)
        rows.append(dict(device=device, UUID=visible[device], command=command, exit_code=result.returncode))
        assert result.returncode==0, result.stderr[-4000:]
    (args.output/'result.json').write_text(json.dumps(dict(completed=True, rows=rows), indent=2)+'\n')
