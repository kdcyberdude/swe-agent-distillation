"""Bounded CPU closure of retained compression integrity and pilot runs."""
import argparse
from pathlib import Path
import runpy
import sys


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('actual','pair','matched','quality'),required=True)
    parser.add_argument('--seed',type=int,choices=(7,11))
    args = parser.parse_args()
    if (args.phase in ('matched','quality')) != (args.seed is not None):
        parser.error('A seed is required only for matched/quality readouts')
    phase = args.phase
    artifacts = Path(__file__).resolve().parents[1]/'results/training_perf/small_sft70_20261016'
    path = artifacts/f'compressible_{phase}_close_v1.py'
    sys.argv = [str(path)]+(['--seed',str(args.seed)] if args.seed is not None else [])
    runpy.run_path(str(path),run_name='__main__')
