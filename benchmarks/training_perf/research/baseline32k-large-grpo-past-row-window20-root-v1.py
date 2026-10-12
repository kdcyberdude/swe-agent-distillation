"""Held two-past-row native→learner provenance; only root admits GPU jobs."""
from types import FunctionType
past_prior=__import__('baseline32k-large-grpo-depth-window-root-v2')
globals().update({name:value for name,value in vars(past_prior).items() if not name.startswith('__')})
native=__import__('baseline32k-large-grpo-past-row-window20-native-runtime-v1')
controller=__import__('baseline32k-large-grpo-past-row-window20-native-controller-v1')
worker=__import__('baseline32k-large-grpo-past-row-window20-learner-worker-v1')
learner_controller=__import__('baseline32k-large-grpo-past-row-window20-learner-controller-v1')
PREFIX='baseline32k-large-grpo-past-row-window20-'
PROOF=HERE/(PREFIX+'CPUproof-v1.json')
NATIVE_JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-past-row-window20-v1'
def source_paths():
    return past_prior.source_paths()|prior.import_closure(__file__)|{HERE/(PREFIX+'CPUproof-v1.py'),PROOF,
        HERE/'baseline32k-large-grpo-depth-window-past-position-localization-readout-v1.json',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/input_batch.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py',
        native.WINDOW_CONTROL/'receipt.json',native.WINDOW_CONTROL/'worker/native-depth-sweep.json',
        HERE/'baseline32k-large-grpo-past-row-stage-localization-readout-v1.json',
        ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-past-row-stage-v1/receipt.json',
        ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-past-row-stage-v1/worker/native-depth-sweep.json',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py'}
def write(path,value):
    if Path(path) in (native.PREP,worker.PREP):
        value=dict(value,local20_window=dict(layer=20,query_position=1431,attended_positions=[408,1432],exact_extra_KV_bytes=16777216,
            source_num_kv_shared_layers=0,own_input_CPU_reference_and_substitution_pending=True),decision='Capture actual local20/1431 full408..1431 KV for own-input reference/substitution; preserve earned past stages; original1609/current/windows/q/sampler/hidden/cache controls must reproduce. No objective or arithmetic change.',
            passive_past_rows=dict(positions=[1430,1431],layers=list(range(60)),fields=['Q','KV_current','O'],
                exact_extra_tensor_bytes=6389760,token_absolute_position_and_native_slot_calibration_required=True,
                original_math_changed=False,backward_steps=0,optimizer_steps=0,new_rollouts=0),
            cost_scope='Original90s arms/all6exclusive/26CPU168GiB. Native3GiB sampled compiler forecast+128MiB diagnostic output+8GiB headroom. Learner~822MiB inheritedPM is separate from128MiB diagnostic payload and6,389,760B new tensors; forecasts are not hard quotas.',
            measured_prior_learner_PM_bytes=821841712,
            learner_forecast_total_output_bytes=821841712+128*2**20,
            numerical_qualified=False,training_quality_qualified=False)
        if Path(path)==worker.PREP:
            paths={NATIVE_JOB/'worker/native-past-row-stage-calibration.json',NATIVE_JOB/'worker/native-past-row-token-identity.json',NATIVE_JOB/'worker/native-window20-calibration.json'}
            closure=read(NATIVE_JOB/'worker/native-depth-sweep.json')
            for row in closure['rows']:
                for item in row['past_rows']:paths.update(Path(field['path']) for field in item['fields'].values())
            value['source_sha256'].update({str(path.resolve()):sha(path) for path in paths})
    return past_prior.write(path,value)
fixture=FunctionType(past_prior.fixture.__code__,globals(),'fixture')
prepare_native=FunctionType(past_prior.prepare_native.__code__,globals(),'prepare_native')
original_calibrated_native=FunctionType(past_prior.original_calibrated_native.__code__,globals(),'original_calibrated_native')
window_calibrated_native=FunctionType(past_prior.calibrated_native.__code__,globals(),'window_calibrated_native')
def calibrated_native():
    value=window_calibrated_native();calibration=read(NATIVE_JOB/'worker/native-past-row-stage-calibration.json')
    require(calibration['all60_original_current_and_windows_reproduced'] and calibration['all60_past_rows_complete']
        and calibration['actual_model_input_identity']['actual_model_input_identity_checked'],
        'Actual native closed/calibrated original controls and all60 actual token/position/slot stages before learner')
    local=read(NATIVE_JOB/'worker/native-window20-calibration.json')
    require(local['every_earned_all60_past_row_control_reproduced'] and local['complete_defined_attended_window'],
        'Actual calibrated unchanged native past/current controls and local20 window before learner')
    return value
prepare_learner_code=prior.changed(past_prior.original_prepare_learner.__code__,{
    'baseline32k-large-grpo-learner-depth-window-v2':'baseline32k-large-grpo-learner-past-row-window20-v1'},{})
prepare_learner=FunctionType(prepare_learner_code,globals(),'prepare_learner')
native_strings={
    'baseline32k-large-grpo-depth-window-native-root-review-v1.json':PREFIX+'native-root-review-v1.json',
    'baseline32k-large-grpo-native-depth-window-v1':'baseline32k-large-grpo-native-past-row-window20-v1',
    'baseline32k-large-grpo-depth-window-native-manifest-v1.json':PREFIX+'native-manifest-v1.json'}
native_namespace=dict(past_prior.native_namespace,runtime=native,controller=controller,write=write)
native_code=prior.changed(past_prior.original_admit_native.__code__,native_strings,{})
original_admit_native=FunctionType(native_code,native_namespace,'original_admit_native')
admit_native=FunctionType(past_prior.admit_native.__code__,globals(),'admit_native')
def route_import(name):return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
learner_namespace=dict(past_prior.learner_namespace,__import__=route_import,write=write,PREFIX=PREFIX)
learner_code=prior.changed(past_prior.original_admit_learner.__code__,{
    'learner-root-review-v2.json':'learner-root-review-v1.json','learner-manifest-v2.json':'learner-manifest-v1.json'},{})
original_admit_learner=FunctionType(learner_code,learner_namespace,'original_admit_learner')
admit_learner=FunctionType(past_prior.admit_learner.__code__,globals(),'admit_learner')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',choices=('native','learner'));parser.add_argument('--admit',choices=('native','learner'));args=parser.parse_args()
    require(not(args.prepare and args.admit),'Separate held preparation from fresh root admission')
    if not(args.prepare or args.admit):print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46}),'CPU coordinator/no GPU visibility');signal.alarm(60)
        result=(prepare_native() if args.prepare=='native' else prepare_learner()) if args.prepare else (admit_native() if args.admit=='native' else admit_learner())
        print(prior.json.dumps(result))
