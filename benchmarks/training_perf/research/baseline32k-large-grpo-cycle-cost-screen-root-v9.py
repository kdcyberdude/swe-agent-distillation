"""Held standalone nativeIR RMS q diagnostic on the original paid first wave."""
from pathlib import Path
from types import CodeType,FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-root-v6')
worker=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v9')
HERE,link=prior.HERE,prior.link
def route(code):
    def item(value):
        if isinstance(value,CodeType):return route(value)
        if isinstance(value,tuple):return tuple(item(part) for part in value)
        return value.replace('cost-screen-controller-v6.py','cost-screen-controller-v9.py').replace('first-parallel-wave-cost-screen-v6','first-wave-native-IR-norm-q-diagnostic-v9').replace('first-parallel-wave-diagnostic-v6','first-wave-native-IR-norm-q-diagnostic-v9') if isinstance(value,str) else value
    return code.replace(co_consts=tuple(item(value) for value in code.co_consts))
raw_write=prior.inherited_write.__globals__['helpers']['write']
def final_write(path,value):
    if path==worker.PREP:
        value['decision']='Test the source-based standalone nativeIR RMS value-dispatch hypothesis on original earned six-call native wave0, comparing retained control6 q errors. Same head/attention/GEMM/residual/q. Stop after no-grad q; original limits unchanged,0backward/AVG/Adam and no full learner qualification.'
        value['cost_decision']='Bounded300s all-six no-grad norm-localization diagnostic; actual firstwave6model+FW closed quickly. Runtime cost/memory and causal interpretation remain unknown.'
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
        value['norm_q_diagnostic']={'scope':'Standalone421nativeIR RMS no-grad values only; no full actor-body/KV/residual/head/gradient qualification.',
            'unchanged_control':link(worker.CONTROL/'receipt.json'),'same_original_first_six_real_calls':True,
            'candidate_q_gate':{'mean_abs':.02,'max_abs':.10},'before_collective_throw_evidence_retained':True,
            'backward_steps':0,'gradient_AVG_executed':False,'Adam_steps':0,
            'training_forward_backward_declaration':'Original training norms/VJP untouched and held, pending matched higherprecision forward/backward verification after this localization.',
            'RMS_native_body':link(worker.NATIVE_IR),'actor_argv_manifest':link(worker.ACTOR),
            'actor_fused_RMS_and_residual_caveat':'Both native standalone/fusedIR functions pinned; this ablation replaces standalone RMS only. Original Gemma4 decoder uses standalone RMS and explicit residual add/returnsNone on the source-bound text path; historical compiled whole-body equivalence unknown.'}
        value['no_grad_input_flag_repair']={'scope':'Only no-gradient-mode guard for original inherited input-gradient hook. Requires-grad flag may remain true under no_grad; gradient-enabled forward rejected;0backward/AVG/Adam.',
            'actual_CPU_Torch_semantics':link(HERE/'baseline32k-large-grpo-no-grad-input-flag-CPUproof-v1.json'),
            'input_hook_source':link(worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/modeling_utils.py'),
            'unchanged_failed8':link(worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-wave-native-IR-norm-q-diagnostic-v8/receipt.json')}
        files=[Path(__file__),Path(worker.__file__),HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v9.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v9.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v9.json',
            Path(prior.__file__),HERE/'baseline32k-large-grpo-cycle-cost-screen-worker-v6.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v6.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v6.json',
            worker.NATIVE_IR,worker.ACTOR,worker.CONTROL/'receipt.json',worker.CONTROL/'worker/launch.json',
            worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py',
            worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py']
        files+=[HERE/'baseline32k-large-grpo-no-grad-input-flag-CPUproof-v1.json',worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/modeling_utils.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-worker-v8.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v8.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-root-v8.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v8.json',
            worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-wave-native-IR-norm-q-diagnostic-v8/receipt.json']
        files+=[worker.CONTROL/f'worker/rank{rank}.parity.json' for rank in range(6)]
        value['source_sha256'].update({str(path):link(path)['sha256'] for path in files})
    return inherited_write(path,value)
def route_import(name):return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
namespace=dict(prior.namespace,__import__=route_import,read=read,write=write)
prepare=FunctionType(prior.prepare.__code__,namespace,prior.prepare.__name__)
replacements={'root-review-v6.json':'root-review-v9.json','manifest-v6.json':'manifest-v9.json'}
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
