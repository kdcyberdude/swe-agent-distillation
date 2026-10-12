"""Exact v1 preparation joins; add v2 routes and the retained interrupt failure."""
import argparse
from pathlib import Path
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v2')
prior=__import__('baseline32k-small-sft-native-early-capture-PREP-build-v1')
HERE,ROOT=worker.HERE,worker.ROOT
EDITS=[("worker.PREFIX+'CPUproof-v1.json'","worker.PREFIX+'CPUproof-v2.json'",1),
    ("worker.PREFIX+name+'-v1.py'","worker.PREFIX+name+'-v2.py'",1),
    ("schema='baseline32k_small_SFT_native_early_capture_PREP_v1'","schema='baseline32k_small_SFT_native_early_capture_PREP_v2'",1),
    ("job_label='baseline32k-small-SFT-native-early-capture-v1'","job_label='baseline32k-small-SFT-native-early-capture-v2'",1)]
prepared=worker.observer.private(prior.build,None,EDITS,globals_override=dict(worker=worker))

def build():
    plan=prepared();old=worker.read(HERE/(worker.PREFIX+'PREP-v1.json'))
    sources=dict(old['source_sha256'])
    for name,digest in plan['source_sha256'].items():
        worker.require(name not in sources or sources[name]==digest,'Unchanged inherited closure')
        sources[name]=digest
    review=HERE/(worker.PREFIX+'independent-review-v1.json')
    for path in [HERE/(worker.PREFIX+'PREP-v1.json'),review]:sources[str(path)]=worker.sha(path)
    worker.require(plan['operation']==old['operation'] and plan['cost']==old['cost'],
        'Only deadline exception handling and version routes change')
    plan['source_sha256']=sources
    plan['retained_v1_review']=dict(path=str(review),sha256=worker.sha(review),
        correction='Capture.error now rethrows TimeoutError/KeyboardInterrupt/SystemExit; ordinary archive failures remain fail-open.')
    return plan

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:worker.write(worker.PREP,build())
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_reads":0}')
