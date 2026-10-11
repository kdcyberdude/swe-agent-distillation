"""Exact append-only source closure for the bounded native auxiliary observer."""
import copy
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-first-layer-root-v3')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-first-layer-root-v3')
controller=__import__('baseline32k-large-grpo-native-first-layer-controller-v4')
runtime=controller.runtime
PROOF=HERE/'baseline32k-large-grpo-native-first-layer-CPUproof-v4.json'
def prepare():
    require(read(PROOF)['passed'] and read(PROOF)['GPU_framework_calls']==0,'Closed exact source and cache-budget proof')
    value=copy.deepcopy(read(prior.runtime.PREP))
    value.update(controller=str(controller.ENTRY),source_proof=ref(PROOF),
        source_scope='Unchanged precompile native auxiliary math/calibration; source closure completion and race-tolerant cache metadata accounting only.')
    paths=[Path(__file__).resolve(),controller.ENTRY,PROOF,
        HERE/'baseline32k-large-grpo-native-first-layer-CPUproof-v4.py',prior.runtime.PREP,
        HERE/'baseline32k-large-grpo-native-first-layer-CPUproof-v3.json',
        HERE/'baseline32k-large-grpo-native-first-layer-CPUproof-v2.py']
    paths += [HERE/f'baseline32k-large-grpo-native-first-layer-{part}-v1.py' for part in ('root','controller','runtime')]
    value['source_sha256'].update({str(path):sha(path) for path in paths})
    controller.validate(value);write(runtime.PREP,value)
    return dict(prepared=ref(runtime.PREP),sources=len(value['source_sha256']),GPU_calls=0)
code=prior.native_admit.__code__
replace={'baseline32k-large-grpo-native-first-layer-root-review-v3.json':'baseline32k-large-grpo-native-first-layer-root-review-v4.json',
    'baseline32k-large-grpo-native-first-layer-correspondence-v3':'baseline32k-large-grpo-native-first-layer-correspondence-v4',
    'baseline32k-large-grpo-native-first-layer-manifest-v3.json':'baseline32k-large-grpo-native-first-layer-manifest-v4.json'}
native_admit=FunctionType(code.replace(co_consts=tuple(replace.get(x,x) if isinstance(x,str) else x for x in code.co_consts)),globals(),'native_admit',prior.native_admit.__defaults__)
admit=FunctionType(prior.admit.__code__,globals(),'admit',prior.admit.__defaults__)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',action='store_true');action.add_argument('--admit',action='store_true')
    args=parser.parse_args()
    if not args.prepare and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46}),'Explicit CPU allocation')
        print(runtime.json.dumps(prepare() if args.prepare else admit()))
