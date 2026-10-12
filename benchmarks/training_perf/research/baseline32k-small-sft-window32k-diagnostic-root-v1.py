"""Original root ingress for the captured 32K native/None/S1 correctness test."""
import argparse
import json
import os
from pathlib import Path
import signal

original_root=__import__('baseline32k-small-sft-window-attention-root-v1')
worker=__import__('baseline32k-small-sft-window32k-diagnostic-worker-v1')
HERE=worker.HERE
edits=[('timeout_seconds=120','timeout_seconds=90'),
    ('payload_hash={str(path):digest.hexdigest()}',
     "payload_hash={str(path):digest.hexdigest()};require(digest.hexdigest()==plan['represented_payload_sha256'],'Actual captured32K payload matches the retained SHA')"),
    ('Historical8166 local operation only; no current32K training/MFU/quality qualification.',
     'Actual candidate-warmup32K inputs and source-derived mask; same native/None/S1 VJPs only. Failed pilot and absolute accuracy holds remain; no training/MFU/quality qualification.')]
scope=dict(vars(original_root),worker=worker,__file__=__file__)
original_admit=worker.private(original_root.admit,edits,scope)


def admit():
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={46},'Root CPU46/no GPU visibility')
    worker.require(worker.sha(worker.PREP)=='b9c135a892b082c46b365b0daa4aa1405f895b5870a947aa9203df86a95c86b9',
        'Frozen same-input32K diagnostic preparation')
    proof=HERE/(worker.PREFIX+'CPUproof-v1.json')
    worker.require(worker.sha(proof)=='5e05a5e08d58e0b34f3746cf0267a26df0168d33f71e301d83b91ca0a89c9ca0',
        'Actual zero-GPU source/interface proof')
    plan=worker.read(worker.PREP)
    worker.require(plan['represented_payload_sha256']=='aec751dcef64177efa7c7cacaab4c59524cb657c127a336234d549ce37c0daf2',
        'Frozen actual failed-pilot candidate warmup operands')
    return original_admit()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    if parser.parse_args().admit:
        signal.alarm(60);print(json.dumps(admit()))
    else:print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"payload_reads":0}')
