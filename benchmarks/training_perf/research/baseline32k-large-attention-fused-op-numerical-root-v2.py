"""Fresh root admission for the same retained masked-full and supervised-tail fixtures."""
import argparse
import inspect
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
old = __import__('baseline32k-large-attention-fused-op-numerical-root-v1')
worker = __import__('baseline32k-large-attention-fused-op-numerical-worker-v2')

source = inspect.getsource(old.admit)
edits = [
    ("('root-review-v1.json', 'manifest-v1.json')", "('root-review-v2.json', 'manifest-v2.json')"),
    ("(PREFIX+'controller-v1.py')", "(PREFIX+'controller-v2.py')"),
]
changed = source
for before, after in edits:
    worker.require(changed.count(before) == 1, 'One exact version-routing seam')
    changed = changed.replace(before, after, 1)
inverse = changed
for before, after in reversed(edits):
    worker.require(inverse.count(after) == 1, 'Unique inverse routing seam')
    inverse = inverse.replace(after, before, 1)
worker.require(inverse == source, 'All original fixture, owner, lease and resource gates preserved')
scope = dict(old.admit.__globals__, worker=worker, __file__=__file__)
exec(compile(changed, str(Path(__file__).resolve())+':routing', 'exec'), scope)
admit = scope['admit']

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46},
                       'Root-only fresh CPU46 admission')
        print(json.dumps(admit()))
    else:
        print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"fixture_payload_reads":0}')
