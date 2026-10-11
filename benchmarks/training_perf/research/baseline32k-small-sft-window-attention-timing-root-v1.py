"""Original native-window admission; same earned payload, timing-only scope."""
import argparse
import json
import os

old=__import__('baseline32k-small-sft-window-attention-root-v1')
worker=__import__('baseline32k-small-sft-window-attention-timing-worker-v1')
edits=[("    payload_hash={str(path):digest.hexdigest()}",
    "    payload_hash={str(path):digest.hexdigest()}\n    require(digest.hexdigest()==plan['same_payload_sha256'], 'Same actual payload as earned native-agreement screen')"),
    ("qualification_scope='Historical8166 local operation only; no current32K training/MFU/quality qualification.'",
     "qualification_scope='Historical8166 paired timing under earned native agreement; absoluteFP32 held; no32K training/MFU/quality qualification.'")]
admit=worker.private(old.admit,edits,dict(old.admit.__globals__,worker=worker,__file__=__file__))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={46},'Root-only fresh CPU46 admission')
        print(json.dumps(admit()))
    else:print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"payload_reads":0}')
