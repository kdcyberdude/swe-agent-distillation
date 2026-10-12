"""Held native/learner local21/25 capture; root alone admits fresh exclusive jobs."""
from pathlib import Path
from types import FunctionType
window_origin=__import__('baseline32k-large-grpo-depth-sweep-root-v2')
globals().update({name:value for name,value in vars(window_origin).items() if not name.startswith('__')})
native=__import__('baseline32k-large-grpo-depth-window-native-runtime-v1')
controller=__import__('baseline32k-large-grpo-depth-window-native-controller-v1')
worker=__import__('baseline32k-large-grpo-depth-window-learner-worker-v1')
learner_controller=__import__('baseline32k-large-grpo-depth-window-learner-controller-v1')
PREFIX='baseline32k-large-grpo-depth-window-'
PROOF=HERE/(PREFIX+'CPUproof-v1.json')
NATIVE_JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-depth-window-v1'
def write(path,value):
    if Path(path) in (native.PREP,worker.PREP):
        value=dict(value,decision='Capture only additional original local21/25 attendedKV windows; all60 currentfields and original q/sampler/hidden/cache controls must reproduce before attribution.',
            passive_local_windows=dict(layers=[21,25],positions=[586,1610],Q_heads=32,KV_heads=16,D=256,
                extra_KV_bytes=33554432,original_current_fields_repeatability_required=True,
                original_math_changed=False,backward_steps=0,optimizer_steps=0),
            cost_scope='Same90s/all6/26CPU168GiB original arms and128MiB output reserve including33,554,432B extra localKV; no rollout or math change.')
    return window_origin.write(path,value)
def source_paths():
    paths=prior.import_closure(__file__)|{HERE/(PREFIX+'CPUproof-v1.py'),PROOF,
        HERE/'baseline32k-large-grpo-depth-sweep-CPUproof-v2.json',
        HERE/'baseline32k-large-grpo-depth-sweep-paired-readout-v2.json',
        native.DEPTH_CONTROL/'receipt.json',native.DEPTH_CONTROL/'worker/native-depth-sweep.json',
        native.DEPTH_CONTROL/'worker/native-depth-sweep-calibration.json',
        worker.DEPTH_CONTROL/'receipt.json',worker.DEPTH_CONTROL/'worker/rank1.learner-depth-sweep.json',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/core/kv_cache_utils.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/kv_cache_interface.py'}
    return paths
fixture=FunctionType(window_origin.fixture.__code__,globals(),'fixture')
prepare_native=FunctionType(window_origin.prepare_native.__code__,globals(),'prepare_native')
original_calibrated_native=FunctionType(window_origin.calibrated_native.__code__,globals(),'original_calibrated_native')
def calibrated_native():
    value=original_calibrated_native();window=read(NATIVE_JOB/'worker/native-depth-window-calibration.json')
    require(window['original_all60_current_Q_KV_O_reproduced'] and window['local_full_windows_complete'],
        'Actual calibrated original60 currentfields and both localwindows before learner authority')
    return value
prepare_learner_code=prior.changed(window_origin.prepare_learner.__code__,{
    'baseline32k-large-grpo-learner-depth-sweep-v1':'baseline32k-large-grpo-learner-depth-window-v1'},{})
prepare_learner=FunctionType(prepare_learner_code,globals(),'prepare_learner')
native_strings={
    'baseline32k-large-grpo-depth-sweep-native-root-review-v2.json':PREFIX+'native-root-review-v1.json',
    'baseline32k-large-grpo-native-depth-sweep-v2':'baseline32k-large-grpo-native-depth-window-v1',
    'baseline32k-large-grpo-depth-sweep-native-manifest-v2.json':PREFIX+'native-manifest-v1.json'}
native_namespace=dict(window_origin.native_namespace,runtime=native,controller=controller,write=write)
native_code=prior.changed(window_origin.original_admit_native.__code__,native_strings,{})
original_admit_native=FunctionType(native_code,native_namespace,'original_admit_native')
admit_native=FunctionType(window_origin.admit_native.__code__,globals(),'admit_native')
def route_import(name):return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
learner_namespace=dict(window_origin.learner_namespace,__import__=route_import,write=write,PREFIX=PREFIX)
original_admit_learner=FunctionType(window_origin.original_admit_learner.__code__,learner_namespace,'original_admit_learner')
admit_learner=FunctionType(window_origin.admit_learner.__code__,globals(),'admit_learner')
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
