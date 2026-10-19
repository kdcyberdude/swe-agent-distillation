"""Exclusive receiver-only retained dense/sparse VJP cost screen."""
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
    cases = [('dense',output/'global-attention'),
        ('sparse',output/'sparse-global34-capture-v1/capture-global34')]
    rows = []
    for name,capture in cases:
        command = [sys.executable,str(Path(__file__).with_name('small_sft_receiver_heads_probe.py')),
            '--capture',str(capture),'--extension',str(args.extension),'--output',str(args.output/name)]
        result = subprocess.run(command,capture_output=True,text=True,timeout=90,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':visible[0]})
        (args.output/(name+'.stdout')).write_text(result.stdout)
        (args.output/(name+'.stderr')).write_text(result.stderr)
        rows.append(dict(name=name,device=0,exit_code=result.returncode,command=command))
        (args.output/'partial.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
        assert result.returncode==0,result.stderr[-4000:]
        assert json.loads((args.output/name/'result.json').read_text())['passed']
    assert sum(path.stat().st_size for path in args.output.rglob('*') if path.is_file())<=64*2**20
    (args.output/'result.json').write_text(json.dumps(dict(completed=True,rows=rows,
        scope='Isolated receiver head4/head1 complete-VJP native-difference and event/wall brackets on retained dense/sparseT32212, unchanged sourcehead4. Both compressed arenas included in12GiB combined bound. Exact FP32 numerical, other leading-dimension alignments, model memory/time/quality/MFU remain unqualified.'),indent=2)+'\n')
