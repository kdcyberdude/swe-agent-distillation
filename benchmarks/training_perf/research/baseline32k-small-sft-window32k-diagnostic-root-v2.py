"""Fresh ingress for the sole metadata-key repair; retain the failed first job."""
import argparse
import json
import os
import signal

previous=__import__('baseline32k-small-sft-window32k-diagnostic-root-v1')
worker=__import__('baseline32k-small-sft-window32k-diagnostic-worker-v2')
HERE=worker.HERE
routes=[("n+'-v1.json'","n+'-v2.json'"),
    ("worker.PREFIX+'controller-v1.py'","worker.PREFIX+'controller-v2.py'")]
scope=dict(vars(previous.original_root),worker=worker,__file__=__file__)
original_admit=worker.private(previous.original_root.admit,previous.edits+routes,scope)
checks=[('b9c135a892b082c46b365b0daa4aa1405f895b5870a947aa9203df86a95c86b9',
         '24dc15698609df33122d82cbfeb10f46c391076c8ca762be23cc699f179bfaf7'),
    ('CPUproof-v1.json','CPUproof-v2.json'),
    ('5e05a5e08d58e0b34f3746cf0267a26df0168d33f71e301d83b91ca0a89c9ca0',
     '17c1243c5d98c0c21b910e7264a1b008697570b8d83cd7cb0a5119022abe9e3f')]
admit=worker.private(previous.admit,checks,dict(vars(previous),worker=worker,HERE=HERE,original_admit=original_admit))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    if parser.parse_args().admit:
        signal.alarm(60);print(json.dumps(admit()))
    else:print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"payload_reads":0}')
