"""Fresh original lease/input admission for one bounded native stage capture."""
import argparse
import json
import os
from pathlib import Path

base = __import__('baseline32k-large-attention-fused-op-integration-root-v2')
old = base.old
worker = __import__('baseline32k-large-attention-sparse-stage-worker-v1')
edits = base.edits + [
    ("('root-review-v2.json', 'manifest-v2.json')", "('root-review-v1.json', 'manifest-v1.json')"),
    ('timeout_seconds=120', 'timeout_seconds=45'),
    ('    additional[str(Path(old.__file__).resolve())] = sha(old.__file__)',
     '    additional[str(Path(old.__file__).resolve())] = sha(old.__file__)\n'
     '    additional[str(Path(base.__file__).resolve())] = sha(base.__file__)'),
    ('Historical1924 whole-attention arithmetic only; no current32K speed, full model, quality or sustained MFU qualification.',
     'Historical1924 native intermediate capture only; no arithmetic, timing,32K training or quality qualification.'),
]
admit = old.worker.operation.numeric.private(old.admit, edits,
    dict(old.admit.__globals__, worker=worker, old=old, base=base,
         PREFIX='baseline32k-large-attention-sparse-stage-', __file__=__file__))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46}, 'Root CPU46 only')
        print(json.dumps(admit()))
    else:
        print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"fixture_payload_reads":0}')
