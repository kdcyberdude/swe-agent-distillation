"""Default-off original6 centered arm, rank2 full update1 passive profile only."""
import argparse
import importlib.util
from pathlib import Path
import signal
from types import FunctionType

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-attention-centered-BF16-training-resume-20261010-'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


worker=load(HERE/(PREFIX+'profile-worker-v1.py'),'held_manual_centered_profile_worker')
ancestor=load(HERE/(PREFIX+'controller-original6-v1.py'),'earned_unprofiled_original6_controller')
prior=ancestor.prior
ROOT,PREP,AP,require=worker.ROOT,worker.PREP,worker.AP,worker.require
SEAMS=((PREFIX+'worker-original6-v1.py',PREFIX+'profile-worker-v1.py'),
    ('CENTERED_BF16_ATTENTION_ORIGINAL6_COMPLETED_ALL_QUALIFICATION_HELD',
     'CENTERED_BF16_ATTENTION_ORIGINAL6_PROFILE_RANK2_COMPLETED_ALL_QUALIFICATION_HELD'),
    ("'inner_MLP_checkpoint_bypassed':True","'inner_MLP_checkpoint_bypassed':True,'rank2_complete_update_profile':True,'diagnostic_timing':True"),
    ('No observers or native rerun.','Only rank2 complete productive update1 passive profile; no native rerun; timings diagnostic.'),
    ("<=1*2**30,'Bounded1GiB retained update1 artifacts'","<=2*2**30,'Bounded2GiB retained original6 profile artifacts'"),
    ("<=1*2**30,'Bounded1GiB final update1 artifacts'","<=2*2**30,'Bounded2GiB final original6 profile artifacts'"))


def controller_source():
    return worker.current.change(ancestor.controller_source(),SEAMS)


_namespace={**ancestor.run.__globals__,**globals()}
run=FunctionType(ancestor.run.__code__,_namespace,'run')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.plan==AP and args.output,'Exact new held original6 centered profile controller')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Whole285s centered original6 profile controller')))
    signal.alarm(285)
    try:run(args.output)
    finally:signal.alarm(0)


if __name__=='__main__':main()
