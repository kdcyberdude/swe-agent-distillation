"""Default-off original root-only admission, bounded launch screen route."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
old = __import__('baseline32k-large-attention-fused-op-numerical-root-v2')
worker = __import__('baseline32k-large-attention-fused-tuning-worker-v1')
edits = [("timeout_seconds=120", "timeout_seconds=90")]
scope = dict(old.old.admit.__globals__, worker=worker,
    PREFIX='baseline32k-large-attention-fused-tuning-', __file__=__file__)
admit = worker.old.private(old.old.admit, edits, scope)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46}, 'Root-only fresh CPU46 admission')
        print(json.dumps(admit()))
    else:
        print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"fixture_payload_reads":0}')
