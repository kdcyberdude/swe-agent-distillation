"""Held common-hidden head q diagnostic on the original paid first wave."""
from pathlib import Path
from types import CodeType,FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-root-v6')
worker=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v10')
HERE,link=prior.HERE,prior.link
def route(code):
    def item(value):
        if isinstance(value,CodeType):return route(value)
        if isinstance(value,tuple):return tuple(item(part) for part in value)
        return value.replace('cost-screen-controller-v6.py','cost-screen-controller-v10.py').replace('first-parallel-wave-cost-screen-v6','first-wave-common-hidden-head-q-diagnostic-v10').replace('first-parallel-wave-diagnostic-v6','first-wave-common-hidden-head-q-diagnostic-v10') if isinstance(value,str) else value
    return code.replace(co_consts=tuple(item(value) for value in code.co_consts))
raw_write=prior.inherited_write.__globals__['helpers']['write']
def final_write(path,value):
    if path==worker.PREP:
        value['decision']='Diagnose original head M128 vsM1 and boundedFP32dot/softcap references on identical actual learnerhidden; originalcontrol6body/Cnorms and qgate retained. Preserveallerrors beforethrow;0backward/AVG/Adam and noactorbody/fulllearnerqualification.'
        value['cost_decision']='Bounded300s all-six no-grad common-hidden-head diagnostic; actual firstwave6model+FW closed quickly. Runtime cost/memory and causal interpretation remain unknown.'
        value['passive_temporal_observation']['scope']='Six original first-wave q/no-grad forwards only;0backward/update/export/reload; no sustained MFU or full-cycle claim.'
    return raw_write(path,value)
inherited_helpers=dict(prior.inherited_write.__globals__['helpers'],write=final_write)
inherited_write=FunctionType(route(prior.inherited_write.__code__),dict(prior.inherited_write.__globals__,worker=worker,helpers=inherited_helpers,__file__=__file__),prior.inherited_write.__name__)
def read(path):
    value=prior.namespace['read'](path)
    if Path(path)==HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-TEMPLATE-v1.json':
        value['operation']=worker.operation()
        value['cost'].update(queue_seconds=300,controller_seconds=280,worker_seconds=240)
        value['timeout_seconds']=300
    return value
def write(path,value):
    if path==worker.PREP:
        value['no_grad_eval_guard_repair']=read(HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v6.json')['no_grad_eval_guard_repair']
        value['head_q_diagnostic']={'scope':'Common actual learner-hidden/head M128 vsM1 and tiledFP32dot reference; originalcontrol6body/Cnorms unchanged, originalM128scores decide q gate. Noactorhidden/wholebody/backwardqualification.',
            'unchanged_control':link(worker.CONTROL/'receipt.json'),'Q_only':True,'backward_steps':0,'gradient_AVG_executed':False,'Adam_steps':0,
            'FP32_vocabulary_tile':4096,'FP32_weight_scratch_bytes':4096*5376*4,'full_FP32_head_copy':False,'FP64_used':False,
            'reference_action_selection':'Before dispatch: worst actual control6 action per each unchanged originalwave0rank, rank1index0pos1610.',
            'native_q_tolerances':{'mean_abs':.02,'max_abs':.10},'diagnostic_op_tolerances':{'relative_L2':.01,'max_BF16_ULP':4.},
            'training_derivative_and_fullquality_held':True,'norm9_failed':link(worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-wave-native-IR-norm-q-diagnostic-v9/receipt.json')}
        files=[Path(__file__),Path(worker.__file__),HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v10.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v10.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v10.json',
            Path(prior.__file__),HERE/'baseline32k-large-grpo-cycle-cost-screen-worker-v6.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v6.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v6.json',
            worker.prior.NATIVE_IR,worker.prior.ACTOR,worker.CONTROL/'receipt.json',worker.CONTROL/'worker/launch.json',
            worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py',
            worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py']
        files+=[HERE/'baseline32k-large-grpo-no-grad-input-flag-CPUproof-v1.json',worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/modeling_utils.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-worker-v8.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v8.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-root-v8.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v8.json',
            worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-wave-native-IR-norm-q-diagnostic-v8/receipt.json']
        files+=[HERE/'baseline32k-large-grpo-cycle-cost-screen-worker-v9.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v9.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-root-v9.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v9.json',worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-wave-native-IR-norm-q-diagnostic-v9/receipt.json']
        files+=[worker.CONTROL/f'worker/rank{rank}.parity.json' for rank in range(6)]
        value['source_sha256'].update({str(path):link(path)['sha256'] for path in files})
    return inherited_write(path,value)
def route_import(name):return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
namespace=dict(prior.namespace,__import__=route_import,read=read,write=write)
prepare=FunctionType(prior.prepare.__code__,namespace,prior.prepare.__name__)
replacements={'root-review-v6.json':'root-review-v10.json','manifest-v6.json':'manifest-v10.json'}
code=prior.admit.__code__.replace(co_consts=tuple(replacements.get(value,value) if isinstance(value,str) else value for value in prior.admit.__code__.co_consts))
admit=FunctionType(code,namespace,prior.admit.__name__)
if __name__=='__main__':
    control=prior.prior.prior.prior
    parser=control.argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',type=Path);action.add_argument('--admit',action='store_true');args=parser.parse_args()
    if args.prepare is None and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert control.os.environ.get('CUDA_VISIBLE_DEVICES')=='' and control.os.sched_getaffinity(0)==({45} if args.prepare else {46})
        control.resource.setrlimit(control.resource.RLIMIT_AS,(2*2**30,2*2**30));control.signal.alarm(120)
        print(namespace['json'].dumps(prepare(args.prepare.resolve()) if args.prepare else admit()))
