"""Reuse earned nativewindow; route only the unexecuted learner retry2 authority."""
from types import FunctionType
window_prior=__import__('baseline32k-large-grpo-depth-window-root-v1')
globals().update({name:value for name,value in vars(window_prior).items() if not name.startswith('__')})
worker=__import__('baseline32k-large-grpo-depth-window-learner-worker-v2')
learner_controller=__import__('baseline32k-large-grpo-depth-window-learner-controller-v2')
RETRY_PROOF=HERE/(PREFIX+'learner-controller-CPUproof-v2.json')
def source_paths():
    return window_prior.source_paths()|prior.import_closure(__file__)|{
        HERE/(PREFIX+'learner-controller-CPUproof-v2.py'),RETRY_PROOF,
        ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-learner-depth-window-v1/receipt.json',
        ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-learner-depth-window-v1/log.txt'}
def write(path,value):
    if Path(path)==worker.PREP:
        value=dict(value,actual_controller_retry_proof=ref(RETRY_PROOF),
            retained_failed_learner1_job='baseline32k-large-grpo-learner-depth-window-v1')
    return window_prior.write(path,value)
prepare_learner_code=prior.changed(window_prior.prepare_learner.__code__,{
    'baseline32k-large-grpo-learner-depth-window-v1':'baseline32k-large-grpo-learner-depth-window-v2'},{})
original_prepare_learner=FunctionType(prepare_learner_code,globals(),'original_prepare_learner')
def prepare_learner():
    require(read(RETRY_PROOF)['passed'],'Actual controller parser/worker import/authority boundary proof')
    return original_prepare_learner()
def route_import(name):return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
learner_namespace=dict(window_prior.learner_namespace,__import__=route_import,write=write,PREFIX=PREFIX)
learner_code=prior.changed(window_prior.original_admit_learner.__code__,{
    'learner-root-review-v1.json':'learner-root-review-v2.json',
    'learner-manifest-v1.json':'learner-manifest-v2.json'},{})
original_admit_learner=FunctionType(learner_code,learner_namespace,'original_admit_learner')
admit_learner=FunctionType(window_prior.admit_learner.__code__,globals(),'admit_learner')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');parser.add_argument('--admit',action='store_true');args=parser.parse_args()
    require(not(args.prepare and args.admit),'Separate held preparation from fresh admission')
    if not(args.prepare or args.admit):print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46}),
            'CPU coordinator/no GPU visibility');signal.alarm(60)
        print(prior.json.dumps(prepare_learner() if args.prepare else admit_learner()))
