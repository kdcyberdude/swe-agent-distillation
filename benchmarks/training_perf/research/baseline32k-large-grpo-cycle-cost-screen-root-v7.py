"""Prepare held wave21; actual cost6 success must precede fresh root admission."""
from pathlib import Path
from types import CodeType,FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-root-v6')
worker=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v7')
HERE,link=prior.HERE,prior.link

def route(code):
    def item(value):
        if isinstance(value,CodeType):return route(value)
        if isinstance(value,tuple):return tuple(item(part) for part in value)
        if not isinstance(value,str):return value
        return value.replace('cost-screen-controller-v6.py','cost-screen-controller-v7.py').replace('first-parallel-wave-cost-screen-v6','long-context-native-wave-cost-screen-v7').replace('first-parallel-wave-diagnostic-v6','long-context-native-wave-diagnostic-v7').replace('Measure actual native first parallel wave: six real calls','Measure actual native wave21: two original long-context real calls plus four nativeT2 rows').replace('Bounded first actual native six-real parallel wave','Bounded actual original longest-context native wave21').replace('Actual first native six-real wave','Actual original native wave21').replace('original_schedule_only_first_round_executed','original_schedule_only_selected_wave_executed')
    return code.replace(co_consts=tuple(item(value) for value in code.co_consts))
inherited_write=FunctionType(route(prior.inherited_write.__code__),dict(prior.inherited_write.__globals__,worker=worker,__file__=__file__),prior.inherited_write.__name__)

def read(path):
    value=prior.namespace['read'](path)
    if Path(path)==HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-TEMPLATE-v1.json':value['operation']=worker.operation()
    return value

def write(path,value):
    if path==worker.PREP:
        old=read(HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v6.json')
        value['no_grad_eval_guard_repair']=old['no_grad_eval_guard_repair']
        value['conditional_long_context_dependency']={'status':'HOLD','required_actual_job':'baseline32k-large-grpo-original-first-parallel-wave-cost-screen-v6',
            'gate':'Closed queue exit0 plus six actual first-wave parity/finite220-gradient/unchanged-adapter/cleanup receipts; reject actual failure or missing evidence.',
            'original_K6_reused_without_rollout_rerun':True,'selected_native_wave':21,'real_ranks':[0,1],'native_T2_padding_ranks':[2,3,4,5],
            'actual_long_context_GPU_memory_numerical_and_cost_unknown':True}
        value['dispatch_hold_reasons']=['Actual successful cost6 measured first-wave prerequisite is still required.','Fresh root source/resource review and exclusively available GPUs0–5 required.']
        files=[Path(__file__),Path(worker.__file__),HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v7.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v7.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v7.json',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-actual-schedule-CPUproof-v7.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-actual-schedule-CPUproof-v7.json',
            Path(prior.__file__),HERE/'baseline32k-large-grpo-cycle-cost-screen-worker-v6.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v6.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v6.json']
        value['source_sha256'].update({str(path):link(path)['sha256'] for path in files})
    elif path==HERE/'baseline32k-large-grpo-cycle-cost-screen-root-review-v7.json':
        value['first_wave6_pass_evidence']=worker.first_wave6_pass()
    return inherited_write(path,value)

def route_import(name):
    return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
namespace=dict(prior.namespace,__import__=route_import,read=read,write=write)
prepare=FunctionType(prior.prepare.__code__,namespace,prior.prepare.__name__)
replacements={'root-review-v6.json':'root-review-v7.json','manifest-v6.json':'manifest-v7.json'}
code=prior.admit.__code__.replace(co_consts=tuple(replacements.get(value,value) if isinstance(value,str) else value for value in prior.admit.__code__.co_consts))
inherited_admit=FunctionType(code,namespace,prior.admit.__name__)
def admit():
    worker.first_wave6_pass()  # Before owner sampling/authority; no invented success.
    return inherited_admit()
if __name__=='__main__':
    control=prior.prior.prior.prior
    parser=control.argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',type=Path);action.add_argument('--admit',action='store_true');args=parser.parse_args()
    if args.prepare is None and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert control.os.environ.get('CUDA_VISIBLE_DEVICES')=='' and control.os.sched_getaffinity(0)==({45} if args.prepare else {46})
        control.resource.setrlimit(control.resource.RLIMIT_AS,(512*2**20,512*2**20));control.signal.alarm(60)
        print(namespace['json'].dumps(prepare(args.prepare.resolve()) if args.prepare else admit()))
