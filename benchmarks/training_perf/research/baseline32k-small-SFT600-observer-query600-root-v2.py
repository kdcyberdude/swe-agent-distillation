"""Retain the failed launch; restore the original allocator in a fresh identity."""
import argparse
import os
from pathlib import Path

old = __import__('baseline32k-small-SFT600-observer-query600-root-v1')
worker = __import__('baseline32k-small-SFT600-observer-query600-worker-v2')
REVIEW = old.HERE / (old.PREFIX + 'root-review-v2.json')
MANIFEST = old.HERE / (old.PREFIX + 'manifest-v2.json')
FAILURE = worker.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT600-original-query600-v1/receipt.json'
PINS = {
    'worker-v2.py': 'a93c506e0d5fb92c93593ff2ddf1463f4fb2085d422856adff8512750d146c68',
    'controller-v2.py': '38890e07a04ec736bb4ff064a7c72f0e1e119f40777e71cbef23c265b9fb01ae',
    'CPUproof-v2.py': '3fb209ba194d4057e1dfedbf8dc933f1d91c02ad2227e3537a2f50d7204b848e',
    'PREP-v2.json': '3fd8aba5be697162af2d796622f7ce4f8d8fe48e4f0d7bbb50fedb015c4cef43',
    'CPUproof-v2.json': 'a8ab767198b5a202438956bebc0f685f54d18e68f67b22c2b2f096cb6dccbd28',
}
edits = [
    ("PREFIX + 'CPUproof-v1.json'", "PREFIX + 'CPUproof-v2.json'", 1),
    ("PREFIX + 'controller-v1.py'", "PREFIX + 'controller-v2.py'", 1),
    ("environment={}, kind='diagnostic'", "environment={'PYTORCH_ALLOC_CONF': 'expandable_segments:True'}, kind='diagnostic'", 1),
    ('    additional[str(Path(__file__).resolve())] = worker.sha(__file__)',
     '    additional[str(Path(__file__).resolve())] = worker.sha(__file__)\n'
     '    additional[str(Path(old.__file__).resolve())] = worker.sha(old.__file__)', 1),
    ('root_checked_metadata_sha256={str(NATIVE_REVIEW): worker.sha(NATIVE_REVIEW)},',
     'root_checked_metadata_sha256={str(NATIVE_REVIEW): worker.sha(NATIVE_REVIEW), str(FAILURE): worker.sha(FAILURE)},\n'
     '            prior_launch_failure=dict(path=str(FAILURE), sha256=worker.sha(FAILURE)),', 1),
]
admit = worker.query.frozen.private(old.admit, None, edits,
    globals_override=dict(old=old, worker=worker, PINS=PINS, REVIEW=REVIEW, MANIFEST=MANIFEST,
                          FAILURE=FAILURE, __file__=__file__))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46}, 'Root CPU46 only')
        worker.require(worker.read(FAILURE)['exit_code'] == 1 and worker.read(FAILURE)['wall_seconds'] < 3,
                       'Retained pretraining allocation-guard failure')
        print(worker.origin.json.dumps(admit()))
    else:
        print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"model_reads":0}')
