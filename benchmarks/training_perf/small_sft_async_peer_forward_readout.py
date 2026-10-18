"""Queue-bound closure of retained receiver-forward scheduling experiments."""
import argparse
from pathlib import Path
import runpy
import sys


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('actual', 'pair'), required=True)
    phase = parser.parse_args().phase
    artifacts = Path(__file__).resolve().parents[1]/'results/training_perf/small_sft70_20261016'
    path = artifacts/f'async_peer_forward_{phase}_close_v1.py'
    sys.argv = [str(path)]
    runpy.run_path(str(path), run_name='__main__')
