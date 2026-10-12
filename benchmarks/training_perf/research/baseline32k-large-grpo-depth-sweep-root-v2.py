"""Append-only hybrid-page repair; retain failed native1 and original learner arm."""
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-depth-sweep-root-v1')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
native=__import__('baseline32k-large-grpo-depth-sweep-native-runtime-v2')
controller=__import__('baseline32k-large-grpo-depth-sweep-native-controller-v2')
PROOF=HERE/(PREFIX+'CPUproof-v2.json')
NATIVE_JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-depth-sweep-v2'
FAILED_NATIVE=origin.NATIVE_JOB
def source_paths():
    return prior.import_closure(__file__)|{HERE/(PREFIX+'CPUproof-v2.py'),PROOF,
        FAILED_NATIVE/'receipt.json',FAILED_NATIVE/'log.txt',FAILED_NATIVE/'worker/native-depth-sweep.json',
        FAILED_NATIVE/'worker/native-KV-calibration.json',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/core/kv_cache_utils.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/kv_cache_interface.py'}
for name in ('fixture','prepare_native','calibrated_native','prepare_learner'):
    value=getattr(origin,name);globals()[name]=FunctionType(value.__code__,globals(),name,value.__defaults__)
native_strings={
    PREFIX+'native-root-review-v1.json':PREFIX+'native-root-review-v2.json',
    'baseline32k-large-grpo-native-depth-sweep-v1':'baseline32k-large-grpo-native-depth-sweep-v2',
    PREFIX+'native-manifest-v1.json':PREFIX+'native-manifest-v2.json'}
native_namespace=dict(origin.native_namespace,runtime=native,controller=controller,write=write)
native_code=prior.changed(origin.original_admit_native.__code__,native_strings,{})
original_admit_native=FunctionType(native_code,native_namespace,'original_admit_native')
admit_native=FunctionType(origin.admit_native.__code__,globals(),'admit_native')
admit_learner=FunctionType(origin.admit_learner.__code__,globals(),'admit_learner')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',choices=('native','learner'))
    parser.add_argument('--admit',choices=('native','learner'));args=parser.parse_args()
    require(not(args.prepare and args.admit),'Separate held preparation from fresh root admission')
    if not args.prepare and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46}),
            'Explicit root coordinator CPU/no GPU visibility');signal.alarm(60)
        result=(prepare_native() if args.prepare=='native' else prepare_learner()) if args.prepare else (
            admit_native() if args.admit=='native' else admit_learner())
        print(prior.json.dumps(result))
