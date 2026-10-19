"""Exact-input matched producer or original-HF quality closure for either seed."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('matched','quality'),required=True)
    parser.add_argument('--seed',type=int,choices=(7,11),required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = root/'benchmarks/results/training_perf/small_sft70_20261016'
    manifest = json.loads((output/f'compressed_MLP_scratch_seed{args.seed}_{args.phase}_inputs_v1.json').read_text())
    assert manifest['seed']==args.seed and manifest['phase']==args.phase
    for name,expected in manifest['files'].items():
        digest = hashlib.sha256()
        with Path(name).open('rb') as stream:
            while block := stream.read(2**20):digest.update(block)
        assert digest.hexdigest()==expected,name
    path = output/f'compressed_MLP_scratch_{args.phase}_close_v1.py'
    sys.argv = [str(path),'--seed',str(args.seed)]
    runpy.run_path(str(path),run_name='__main__')
