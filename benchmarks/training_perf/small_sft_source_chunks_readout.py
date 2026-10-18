"""Queue-bound operation and full-model closures for source MLP chunk geometry."""
import argparse
from pathlib import Path
import runpy
import sys


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('operation','actual'),required=True)
    phase = parser.parse_args().phase
    artifacts = Path(__file__).resolve().parents[1]/'results/training_perf/small_sft70_20261016'
    path = artifacts/f'source_chunks_{phase}_close_v1.py'
    sys.argv = [str(path)]
    runpy.run_path(str(path),run_name='__main__')
