"""Correct only current identity metadata before the held learner PREP exists."""
import argparse
import os
from pathlib import Path
import signal
from types import FunctionType
prior=__import__('baseline32k-large-grpo-layer0-attention-seam-root-v1')
def identities(value):
    value['worker']=prior.ref(prior.worker.ENTRY)
    value['controller']=prior.ref(Path(prior.learner_controller.__file__).resolve())
    value['actual_learner_PREP_path']=str(prior.worker.PREP)
    value['actual_learner_AP_path']=str(prior.worker.AP)
    value['source_sha256'][str(Path(__file__).resolve())]=prior.sha(__file__)
    return value
def write(path,value):
    if path==prior.worker.PREP:value=identities(value)
    return prior.write(path,value)
prepare=FunctionType(prior.prepare_learner.__code__,dict(prior.prepare_learner.__globals__,write=write),prior.prepare_learner.__name__)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if not args.prepare:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        prior.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45 held metadata preparation only')
        signal.alarm(60);print(prior.json.dumps(prepare()))
