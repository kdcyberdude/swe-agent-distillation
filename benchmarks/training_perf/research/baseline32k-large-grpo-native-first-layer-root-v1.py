"""Source-held calibrated native auxiliary output; root alone admits/queues."""
import copy
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-body-replay-root-v5')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=origin
runtime=__import__('baseline32k-large-grpo-native-first-layer-runtime-v1')
controller=__import__('baseline32k-large-grpo-native-first-layer-controller-v1')
PROOF=HERE/'baseline32k-large-grpo-native-first-layer-CPUproof-v1.json'

def fixture():
    value=copy.deepcopy(prior.runtime.check_fixture(read(prior.runtime.FIXTURE)))
    value['operation']=runtime.operation()
    value['underlying_evidence']['reproduced_native_v5']=ref(runtime.CONTROL/'worker/native-body-witness.json')
    runtime.check_fixture(value);return value

def prepare():
    actual=read(runtime.CONTROL/'worker/native-body-witness.json')
    require(read(runtime.CONTROL/'receipt.json')['exit_code']==0
        and read(runtime.CONTROL/'worker/diagnostic-result.json')['historical_q_reproduced'] is True
        and actual['native_q']==-.20557022094726562
        and actual['BF16_hidden_sha256']==runtime.operation()['native_control_final_hidden_sha256']
        and read(runtime.CONTROL/'worker/target-prefix-cache.json')['actual_num_cached_tokens']==1216,
        'Earned reproduced native control and actual cache-hit dependency')
    value=fixture()
    if runtime.FIXTURE.exists():require(read(runtime.FIXTURE)==value,'Exact retained auxiliary fixture')
    else:write(runtime.FIXTURE,value)
    require(read(PROOF)['passed'] and read(PROOF)['GPU_framework_calls']==0,'Exact new CPU interface/lifecycle proof')
    plan=copy.deepcopy(read(prior.runtime.PREP));pins=plan['source_sha256']
    paths=[Path(__file__).resolve(),Path(runtime.__file__).resolve(),controller.ENTRY,Path(prior.__file__).resolve(),
        runtime.FIXTURE,PROOF,HERE/'baseline32k-large-grpo-native-first-layer-CPUproof-v1.py',prior.runtime.PREP]
    paths += [runtime.CONTROL/name for name in ('receipt.json','worker/native-body-witness.json','worker/diagnostic-result.json','worker/target-prefix-cache.json')]
    site=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    paths += [site/name for name in ('model_executor/models/interfaces.py','model_executor/models/gemma4_mm.py')]
    pins.update({str(path):sha(path) for path in paths})
    plan.update(operation=runtime.operation(),controller=str(controller.ENTRY),fixture=str(runtime.FIXTURE),
        decision='Calibrate native auxiliary-output observer against reproduced q/postsoftcap row/finalhidden, then retain embedding/layer0 finalquery rows. Learner original1646 control follows separately.',
        source_scope='Original engine/Marlin/norm/head/cache/sampling; built-in auxiliary output can recompile and must pass matched output calibration.',
        additional_auxiliary_live_tensor_upper_bound_bytes=22020096,
        cost='Native startup+warm1240+target1610+two auxiliary boundary rows;≤300s/all6exclusive. Actual compilation/peak memory unknown.',source_proof=ref(PROOF))
    controller.validate(plan);write(runtime.PREP,plan)
    return dict(prepared=ref(runtime.PREP),fixture=ref(runtime.FIXTURE),sources=len(pins),GPU_calls=0)

code=prior.admit.__code__
replace={'baseline32k-large-grpo-native-body-replay-root-review-v5.json':'baseline32k-large-grpo-native-first-layer-root-review-v1.json',
    'baseline32k-large-grpo-retained-first-token-native-body-replay-v5':'baseline32k-large-grpo-native-first-layer-correspondence-v1',
    'baseline32k-large-grpo-native-body-replay-manifest-v5.json':'baseline32k-large-grpo-native-first-layer-manifest-v1.json'}
admit=FunctionType(code.replace(co_consts=tuple(replace.get(x,x) if isinstance(x,str) else x for x in code.co_consts)),globals(),'admit',prior.admit.__defaults__)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',action='store_true');action.add_argument('--admit',action='store_true')
    args=parser.parse_args()
    if not args.prepare and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46}),'Explicit CPU allocation')
        print(runtime.json.dumps(prepare() if args.prepare else admit()))
