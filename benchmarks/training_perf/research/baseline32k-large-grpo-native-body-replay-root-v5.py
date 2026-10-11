"""Held exact warm counterfactual with actual native cache-hit receipts."""
import copy
from pathlib import Path
from types import FunctionType
base = __import__('baseline32k-large-grpo-native-body-replay-root-v4')
globals().update({name:value for name,value in vars(base).items() if not name.startswith('__')})
prior = base
runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v5')
controller = __import__('baseline32k-large-grpo-native-body-replay-controller-v5')
PROOF = HERE/'baseline32k-large-grpo-native-body-replay-CPUproof-v5.json'

def fixture():
    value = copy.deepcopy(prior.runtime.check_fixture(read(prior.runtime.FIXTURE)))
    value['operation'] = runtime.operation()
    runtime.check_fixture(value)
    return value

def prepare():
    value = fixture()
    if runtime.FIXTURE.exists():require(read(runtime.FIXTURE) == value,'Exact immutable cache-metric fixture')
    else:write(runtime.FIXTURE,value)
    require(read(PROOF)['passed'] is True and read(PROOF)['GPU_framework_calls'] == 0,
        'Actual new native API metric and source-inverse proof')
    plan = copy.deepcopy(read(prior.runtime.PREP))
    pins = plan['source_sha256']
    paths = [Path(__file__).resolve(),Path(runtime.__file__).resolve(),controller.ENTRY,Path(prior.__file__).resolve(),
        runtime.FIXTURE,PROOF,HERE/'baseline32k-large-grpo-native-body-replay-CPUproof-v5.py',prior.runtime.PREP,
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/outputs.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/engine/output_processor.py']
    pins.update({str(path):sha(path) for path in paths})
    plan.update(operation=runtime.operation(),controller=str(controller.ENTRY),fixture=str(runtime.FIXTURE),
        source_scope='Unchanged native-v3 observer/math and v4 warm/reset protocol; host native API cache-hit receipts only.',
        source_proof=ref(PROOF))
    controller.validate(plan);write(runtime.PREP,plan)
    return dict(prepared=ref(runtime.PREP),fixture=ref(runtime.FIXTURE),sources=len(pins),GPU_calls=0)

code = prior.admit.__code__
constants = tuple(x.replace('native-body-replay-root-review-v4','native-body-replay-root-review-v5')
    .replace('retained-first-token-native-body-replay-v4','retained-first-token-native-body-replay-v5')
    .replace('native-body-replay-manifest-v4','native-body-replay-manifest-v5') if isinstance(x,str) else x for x in code.co_consts)
admit = FunctionType(code.replace(co_consts=constants),globals(),'admit',prior.admit.__defaults__)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group();action.add_argument('--prepare',action='store_true');action.add_argument('--admit',action='store_true')
    args = parser.parse_args()
    if not args.prepare and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == ({45} if args.prepare else {46}),
            'Explicit root preparation/admission CPU allocation')
        print(runtime.json.dumps(prepare() if args.prepare else admit()))
