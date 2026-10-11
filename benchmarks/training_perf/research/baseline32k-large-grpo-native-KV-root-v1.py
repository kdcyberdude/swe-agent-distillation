"""Held native existing-cache witness; root alone may admit the bounded diagnostic."""
import copy
from pathlib import Path
import shutil
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-body-replay-root-v5')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-body-replay-root-v5')
runtime=__import__('baseline32k-large-grpo-native-KV-runtime-v1')
controller=__import__('baseline32k-large-grpo-native-KV-controller-v1')
PROOF=HERE/'baseline32k-large-grpo-native-KV-CPUproof-v1.json'
def fixture():
    value=copy.deepcopy(prior.fixture());value['operation']=runtime.operation();runtime.check_fixture(value);return value
def prepare():
    value=fixture()
    if runtime.FIXTURE.exists():require(read(runtime.FIXTURE)==value,'Exact immutable native KV retained fixture')
    else:write(runtime.FIXTURE,value)
    require(read(PROOF)['passed'] and read(PROOF)['GPU_framework_calls']==0,'Actual new cache metadata and callback CPU proof')
    plan=copy.deepcopy(read(prior.runtime.PREP))
    paths=[Path(__file__).resolve(),Path(runtime.__file__).resolve(),controller.ENTRY,runtime.FIXTURE,
        PROOF,HERE/'baseline32k-large-grpo-native-KV-CPUproof-v1.py',Path(prior.__file__).resolve(),prior.runtime.PREP]
    paths += [runtime.CONTROL/name for name in ('receipt.json','worker/native-body-witness.json','worker/target-prefix-cache.json')]
    site=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    paths += [site/name for name in ('v1/worker/gpu/model_runner.py','v1/worker/gpu/attn_utils.py',
        'v1/worker/gpu/block_table.py','v1/attention/backends/triton_attn.py',
        'model_executor/layers/attention/attention.py','model_executor/models/gemma4.py')]
    plan['source_sha256'].update({str(path):sha(path) for path in paths})
    plan.update(operation=runtime.operation(),controller=str(controller.ENTRY),fixture=str(runtime.FIXTURE),source_proof=ref(PROOF),
        decision='Observe actual already-written native layer0 K/V at the original sampler boundary; require original q/full sampler/finalhidden/cache reproduction before comparison with full1646 learner.',
        source_scope='Original BODY5 engine/options/compile-cache/model return/attention unchanged;16KiB selected cache-row observation and scalar host calibration only.',
        output_disk_reserve_bytes=32*2**20,potential_native_cache_growth_reserve_bytes=3*2**30,
        cache_growth_reserve_is_not_runtime_quota=True,preserved_disk_headroom_bytes=8*2**30,
        additional_live_GPU_tensor_bytes_at_most=16384,
        cost='300s/all6exclusive/activeGPU5; earned BODY5 native compile cache reused by native loader. No new training/rollout or speed comparison.')
    controller.validate(plan);write(runtime.PREP,plan)
    return dict(prepared=ref(runtime.PREP),sources=len(plan['source_sha256']),GPU_calls=0)
code=prior.admit.__code__
replace={'baseline32k-large-grpo-native-body-replay-root-review-v5.json':'baseline32k-large-grpo-native-KV-root-review-v1.json',
    'baseline32k-large-grpo-retained-first-token-native-body-replay-v5':'baseline32k-large-grpo-native-layer0-KV-correspondence-v1',
    'baseline32k-large-grpo-native-body-replay-manifest-v5.json':'baseline32k-large-grpo-native-KV-manifest-v1.json'}
native_admit=FunctionType(code.replace(co_consts=tuple(replace.get(x,x) if isinstance(x,str) else x for x in code.co_consts)),globals(),'native_admit',prior.admit.__defaults__)
def admit():
    require(shutil.disk_usage(ROOT).free>=11*2**30+32*2**20,'3GiB possible native cache growth+32MiB receipts+8GiB preserved headroom')
    return native_admit()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',action='store_true');action.add_argument('--admit',action='store_true')
    args=parser.parse_args()
    if not args.prepare and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46}),'Explicit CPU allocation')
        print(runtime.json.dumps(prepare() if args.prepare else admit()))
