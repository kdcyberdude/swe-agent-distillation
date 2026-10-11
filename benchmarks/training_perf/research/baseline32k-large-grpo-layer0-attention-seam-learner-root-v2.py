"""Correct review descriptor return; preserve failed authority1 and native capture."""
import argparse
import copy
import os
from pathlib import Path
import signal
from types import FunctionType
prior=__import__('baseline32k-large-grpo-layer0-attention-seam-root-v1')
worker=__import__('baseline32k-large-grpo-layer0-attention-seam-learner-worker-v2')
controller=__import__('baseline32k-large-grpo-layer0-attention-seam-learner-controller-v2')
HERE,ROOT,PREFIX=prior.HERE,prior.ROOT,prior.PREFIX
PROOF=HERE/(PREFIX+'learner-CPUproof-v2.json')
def write(path,value):
    prior.write(path,value)
    return prior.ref(path)
def proposal(*,include_proof=True):
    prior.calibrated_native()
    value=copy.deepcopy(prior.read(worker.prior.PREP))
    value.update(job_label='baseline32k-large-grpo-learner-layer0-attention-seam-v2',
        worker=prior.ref(worker.ENTRY),controller=prior.ref(Path(controller.__file__).resolve()),
        actual_learner_PREP_path=str(worker.PREP),actual_learner_AP_path=str(worker.AP))
    value['command'][1]=str(Path(controller.__file__).resolve())
    value['review_descriptor_return_repair']=dict(actual_failure='Original write() returnedNone; root review descriptor was None and queue_sources rejected it before dispatch.',
        prior_authority=prior.ref(worker.prior.AP),prior_PREP=prior.ref(worker.prior.PREP),
        prior_review=prior.ref(HERE/(PREFIX+'learner-root-review-v1.json')),
        original_review_and_failed_AP_preserved=True,original_arithmetic_and_controls_unchanged=True)
    paths=prior.import_closure(__file__)|{HERE/(PREFIX+'learner-CPUproof-v2.py'),worker.prior.PREP,
        worker.prior.AP,HERE/(PREFIX+'learner-root-review-v1.json')}
    if include_proof:
        prior.require(prior.read(PROOF)['passed'],'Actual literal review-production/queue_sources CPU contract')
        paths.add(PROOF);value['review_descriptor_return_repair']['CPU_proof']=prior.ref(PROOF)
    value['source_sha256'].update({str(path.resolve()):prior.sha(path) for path in paths})
    return value
def prepare():
    value=proposal();write(worker.PREP,value)
    return dict(prepared=prior.ref(worker.PREP),GPU_calls=0,root_admission_required=True)
def route_import(name):return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
namespace=dict(prior.learner_namespace,__import__=route_import,write=write)
strings={'learner-root-review-v1.json':'learner-root-review-v2.json','learner-manifest-v1.json':'learner-manifest-v2.json'}
code=prior.changed(prior.original_admit_learner.__code__,strings,{})
original_admit=FunctionType(code,namespace,'original_admit')
def admit():
    prior.calibrated_native()
    return original_admit()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group()
    action.add_argument('--prepare',action='store_true');action.add_argument('--admit',action='store_true');args=parser.parse_args()
    if not args.prepare and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        prior.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46}),
            'Separate held CPU45 preparation and fresh CPU46 root admission');signal.alarm(60)
        print(prior.json.dumps(prepare() if args.prepare else admit()))
