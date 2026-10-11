"""Held precompile auxiliary-output route with exact earned native control."""
import copy
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-first-layer-root-v1')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-first-layer-root-v1')
runtime=__import__('baseline32k-large-grpo-native-first-layer-runtime-v2')
controller=__import__('baseline32k-large-grpo-native-first-layer-controller-v2')
PROOF=HERE/'baseline32k-large-grpo-native-first-layer-CPUproof-v2.json'

def fixture():
    value=copy.deepcopy(prior.runtime.check_fixture(read(prior.runtime.FIXTURE)))
    value['operation']=runtime.operation();runtime.check_fixture(value);return value

def prepare():
    actual=read(runtime.CONTROL/'worker/native-body-witness.json')
    require(read(runtime.CONTROL/'receipt.json')['exit_code']==0
        and actual['native_q']==runtime.operation()['native_control_q']
        and actual['BF16_hidden_sha256']==runtime.operation()['native_control_final_hidden_sha256']
        and read(runtime.CONTROL/'worker/target-prefix-cache.json')['actual_num_cached_tokens']==1216,
        'Exact earned native correspondence before new observation')
    value=fixture()
    if runtime.FIXTURE.exists():require(read(runtime.FIXTURE)==value,'Immutable exact auxiliary fixture')
    else:write(runtime.FIXTURE,value)
    require(read(PROOF)['passed'] and read(PROOF)['GPU_framework_calls']==0,'Closed new precompile/API protocol proof')
    native5=__import__('baseline32k-large-grpo-native-body-replay-runtime-v5')
    plan=copy.deepcopy(read(native5.PREP));pins=plan['source_sha256']
    paths=[Path(__file__).resolve(),Path(runtime.__file__).resolve(),controller.ENTRY,runtime.EARLY_WORKER,
        Path(prior.__file__).resolve(),Path(prior.runtime.__file__).resolve(),prior.controller.ENTRY,
        runtime.FIXTURE,PROOF,HERE/'baseline32k-large-grpo-native-first-layer-CPUproof-v2.py',native5.PREP]
    paths+=[runtime.CONTROL/name for name in ('receipt.json','worker/native-body-witness.json','worker/diagnostic-result.json','worker/target-prefix-cache.json')]
    site=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    paths+=[site/name for name in ('model_executor/models/interfaces.py','model_executor/models/gemma4_mm.py',
        'v1/worker/worker_base.py','compilation/wrapper.py','compilation/decorators.py')]
    pins.update({str(path):sha(path) for path in paths})
    plan.update(operation=runtime.operation(),controller=str(controller.ENTRY),fixture=str(runtime.FIXTURE),
        decision='Retain native embedding/layer0 outputs with early native auxiliary API; require warm-v5 q/full sampler row/finalhidden/cache reproduction before layer attribution.',
        source_scope='Only precompile native auxiliary-output configuration and observer receipts; native Marlin/norm/head/cache/sampling unchanged.',
        additional_auxiliary_live_tensor_upper_bound_bytes=22020096,
        cost='Native isolated-cache startup+warm1240+target1610+two auxiliary rows;300s/all6exclusive. Actual compile/memory unknown.',source_proof=ref(PROOF))
    controller.validate(plan);write(runtime.PREP,plan)
    return dict(prepared=ref(runtime.PREP),fixture=ref(runtime.FIXTURE),sources=len(pins),GPU_calls=0)

code=prior.admit.__code__
replace={'baseline32k-large-grpo-native-first-layer-root-review-v1.json':'baseline32k-large-grpo-native-first-layer-root-review-v2.json',
    'baseline32k-large-grpo-native-first-layer-correspondence-v1':'baseline32k-large-grpo-native-first-layer-correspondence-v2',
    'baseline32k-large-grpo-native-first-layer-manifest-v1.json':'baseline32k-large-grpo-native-first-layer-manifest-v2.json'}
admit=FunctionType(code.replace(co_consts=tuple(replace.get(x,x) if isinstance(x,str) else x for x in code.co_consts)),globals(),'admit',prior.admit.__defaults__)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',action='store_true');action.add_argument('--admit',action='store_true')
    args=parser.parse_args()
    if not args.prepare and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46}),'Explicit CPU allocation')
        print(runtime.json.dumps(prepare() if args.prepare else admit()))
