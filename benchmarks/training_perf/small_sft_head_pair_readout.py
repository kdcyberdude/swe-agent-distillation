"""Close retained physical0/2 component timings and ownership evidence."""
from pathlib import Path
import argparse
import runpy


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=('original','lazy','batched'),default='original')
    variant=parser.parse_args().variant
    artifacts=Path(__file__).resolve().parents[1]/'results/training_perf/small_sft70_20261016'
    name='head_pair_close_v1.py' if variant=='original' else f'head_pair_{variant}_close_v1.py'
    runpy.run_path(str(artifacts/name),run_name='__main__')
