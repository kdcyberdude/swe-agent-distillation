"""Held calibrated auxiliary packet, with reserved private-cache bytes and headroom."""
import copy
import inspect
from pathlib import Path
import shutil
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-first-layer-root-v2')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-first-layer-root-v2')
runtime=__import__('baseline32k-large-grpo-native-first-layer-runtime-v3')
controller=__import__('baseline32k-large-grpo-native-first-layer-controller-v3')
PROOF=HERE/'baseline32k-large-grpo-native-first-layer-CPUproof-v3.json'
def fixture():
    value=copy.deepcopy(prior.fixture());value['operation']=runtime.operation();runtime.check_fixture(value);return value
def add_cache_reserve(plan):
    pins=plan['source_sha256']
    paths=[Path(__file__).resolve(),Path(runtime.__file__).resolve(),controller.ENTRY,
        HERE/'baseline32k-large-grpo-native-first-layer-CPUproof-v3.py',PROOF,
        HERE/'baseline32k-large-grpo-native-first-layer-controller-v2.py',
        HERE/'baseline32k-large-grpo-native-first-layer-CPUproof-v2.json']
    pins.update({str(path):sha(path) for path in paths})
    plan.update(disk_reserve_bytes=3*2**30,preserved_disk_headroom_bytes=8*2**30,
        private_cache_budget_bytes=3*2**30,cache_budget_enforcement=runtime.operation()['cache_budget_enforcement'],
        existing_owned_native_v2_cache_metadata_only_bytes=938021149,
        cost='300s diagnostic, fresh auxiliary cache reserved3GiB plus8GiB preserved headroom; compilation is not a speed comparison.')
    return plan
original_prepare_source=inspect.getsource(prior.prepare)
prepare_before='controller.validate(plan);write(runtime.PREP,plan)'
prepare_after='add_cache_reserve(plan);controller.validate(plan);write(runtime.PREP,plan)'
require(original_prepare_source.count(prepare_before)==1,'One final native preparation write')
prepare_source=original_prepare_source.replace(prepare_before,prepare_after,1)
require(prepare_source.replace(prepare_after,prepare_before,1)==original_prepare_source,'Only cache budget/pins added before immutable PREP write')
exec(compile(prepare_source,str(Path(__file__).resolve())+':cache_budget_preparation','exec'),globals())
code=prior.admit.__code__
replace={'baseline32k-large-grpo-native-first-layer-root-review-v2.json':'baseline32k-large-grpo-native-first-layer-root-review-v3.json',
    'baseline32k-large-grpo-native-first-layer-correspondence-v2':'baseline32k-large-grpo-native-first-layer-correspondence-v3',
    'baseline32k-large-grpo-native-first-layer-manifest-v2.json':'baseline32k-large-grpo-native-first-layer-manifest-v3.json'}
native_admit=FunctionType(code.replace(co_consts=tuple(replace.get(x,x) if isinstance(x,str) else x for x in code.co_consts)),globals(),'native_admit',prior.admit.__defaults__)
def admit():
    plan=read(runtime.PREP)
    require(plan['disk_reserve_bytes']==3*2**30 and plan['preserved_disk_headroom_bytes']==8*2**30
        and shutil.disk_usage(ROOT).free>=11*2**30,'Fresh3GiB cache reserve plus8GiB preserved disk headroom')
    return native_admit()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',action='store_true');action.add_argument('--admit',action='store_true')
    args=parser.parse_args()
    if not args.prepare and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46}),'Explicit CPU allocation')
        print(runtime.json.dumps(prepare() if args.prepare else admit()))
