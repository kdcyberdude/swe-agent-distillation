"""CPU-held warm-cache preparation; root alone reviews/admit/queues."""
import copy
from pathlib import Path
from types import FunctionType
prior = __import__('baseline32k-large-grpo-native-body-replay-root-v3')
globals().update({name:value for name,value in vars(prior).items() if not name.startswith('__')})
runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v4')
controller = __import__('baseline32k-large-grpo-native-body-replay-controller-v4')
PROOF = HERE/'baseline32k-large-grpo-native-body-replay-CPUproof-v4.json'
COLD = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-retained-first-token-native-body-replay-v3'

def fixture():
    value = copy.deepcopy(prior.runtime.check_fixture(read(prior.runtime.FIXTURE)))
    value['operation'] = runtime.operation()
    value['scope'] = 'Controlled warm-cache detached counterfactual; no historical actorhidden or CURRENT authority.'
    value['underlying_evidence']['cold_native_v3'] = ref(COLD/'worker/native-body-witness.json')
    runtime.check_fixture(value)
    return value

def prepare():
    require(read(COLD/'receipt.json')['exit_code'] == 0
        and read(COLD/'worker/diagnostic-result.json')['historical_q_reproduced'] is False
        and read(COLD/'worker/native-body-witness.json')['native_q'] == -0.22893142700195312,
        'Earned cold q failed historical reproduction; exact next conditional branch')
    value = fixture()
    if runtime.FIXTURE.exists():require(read(runtime.FIXTURE) == value,'Exact immutable warm fixture')
    else:write(runtime.FIXTURE,value)
    require(read(PROOF)['passed'] is True and read(PROOF)['GPU_framework_calls'] == 0,
        'Actual CPU guard/route/codec proof before new root admission')
    plan = copy.deepcopy(read(prior.runtime.PREP))
    pins = plan['source_sha256']
    paths = [Path(__file__).resolve(),Path(runtime.__file__).resolve(),controller.ENTRY,
        Path(prior.__file__).resolve(),runtime.FIXTURE,PROOF,HERE/'baseline32k-large-grpo-native-body-replay-CPUproof-v4.py',
        prior.runtime.PREP,COLD/'receipt.json',COLD/'worker/native-body-witness.json',COLD/'worker/diagnostic-result.json']
    pins.update({str(path):sha(path) for path in paths})
    plan.update(operation=runtime.operation(),controller=str(controller.ENTRY),fixture=str(runtime.FIXTURE),
        decision='Measure native warm-prefix/cache/chunk effect on retained q; historical actorhidden remains unknown unless scalar reproduced.',
        cost='Same native startup+warm1240+target1610, two discarded unforced tokens, no223 earned actions;300s/all6exclusive.',
        source_scope='Byte-identical native-v3 install/head/sample/lease guards; only controlled prefixcache preparation differs.',source_proof=ref(PROOF))
    controller.validate(plan);write(runtime.PREP,plan)
    return dict(prepared=ref(runtime.PREP),fixture=ref(runtime.FIXTURE),sources=len(pins),GPU_calls=0)

# Actual fresh root source/resource admission remains unchanged; only its version paths vary.
code = prior.admit.__code__
constants = tuple(x.replace('native-body-replay-root-review-v3','native-body-replay-root-review-v4')
    .replace('retained-first-token-native-body-replay-v3','retained-first-token-native-body-replay-v4')
    .replace('native-body-replay-manifest-v3','native-body-replay-manifest-v4') if isinstance(x,str) else x for x in code.co_consts)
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
