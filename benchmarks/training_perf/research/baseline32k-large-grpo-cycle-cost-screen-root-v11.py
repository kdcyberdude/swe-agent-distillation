"""Held passive learner boundaries on the full earned original first wave."""
from pathlib import Path
from types import CodeType,FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-root-v10')
worker=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v11')
HERE,link=prior.HERE,prior.link
def route(code):
    def item(value):
        if isinstance(value,CodeType):return route(value)
        if isinstance(value,tuple):return tuple(item(part) for part in value)
        return value.replace('cost-screen-controller-v10.py','cost-screen-controller-v11.py').replace(
            'first-wave-common-hidden-head-q-diagnostic-v10','first-wave-passive-learner-boundaries-q-diagnostic-v11') if isinstance(value,str) else value
    return code.replace(co_consts=tuple(item(value) for value in code.co_consts))
raw_write=prior.raw_write
def final_write(path,value):
    if path==worker.PREP:
        value['decision']='Retain passive original embedding/layer0 and finalhidden witnesses on same full first-wave rows, preserving M128 q gate. Require original q/finalhidden reproduction before cross-body attribution.'
        value['cost_decision']='300s all-six Q-only observer; unchanged original6/HEAD10 body and real rows. NoBackward/AVG/Adam/newrollouts; native auxiliary calibration remains separate dependency.'
        value['passive_temporal_observation']['scope']='Six original first-wave no-grad forwards; no sustained MFU, learner update, or complete cycle.'
    return raw_write(path,value)
inherited_helpers=dict(prior.inherited_helpers,write=final_write)
inherited_write=FunctionType(route(prior.inherited_write.__code__),dict(prior.inherited_write.__globals__,worker=worker,helpers=inherited_helpers,__file__=__file__),prior.inherited_write.__name__)
read=FunctionType(prior.read.__code__,dict(prior.read.__globals__,worker=worker),prior.read.__name__)
def write(path,value):
    if path==worker.PREP:
        value['no_grad_eval_guard_repair']=read(HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v6.json')['no_grad_eval_guard_repair']
        value['passive_learner_boundary_observer']=dict(original_rank1_full_row_tokens=1646,
            same_native_rank1_prefix_tokens=1610,prediction_position=1609,action_position=1610,token_id=100,
            no_row_shortening=True,hook_returns_none=True,all_hooks_removed_on_original_q_rejection=True,
            original_q_mean_limit=.02,original_q_max_limit=.10,control_repeatability_q_max_abs=1e-4,
            final_hidden_hash_scope='Observer repeatability; not numerical/training quality.',
            native_counterpart_job='baseline32k-large-grpo-native-first-layer-correspondence-v4',
            attribution_held_until_both_controls_reproduce=True)
        paths=[Path(__file__),Path(worker.__file__),HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v11.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v11.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v11.json',
            Path(prior.__file__),HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v10.json',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-worker-v10.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v10.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v10.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v10.json',
            worker.NATIVE_INPUT,worker.HEAD_CONTROL/'receipt.json',worker.CONTROL/'receipt.json',
            worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py']
        paths += [worker.HEAD_CONTROL/f'worker/rank{rank}.head.json' for rank in range(6)]
        paths += [worker.CONTROL/f'worker/rank{rank}.parity.json' for rank in range(6)]
        value['source_sha256'].update({str(path):link(path)['sha256'] for path in paths})
    return inherited_write(path,value)
def route_import(name):return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
namespace=dict(prior.namespace,__import__=route_import,read=read,write=write)
prepare=FunctionType(prior.prepare.__code__,namespace,prior.prepare.__name__)
replacements={'root-review-v10.json':'root-review-v11.json','manifest-v10.json':'manifest-v11.json'}
code=prior.admit.__code__.replace(co_consts=tuple(replacements.get(value,value) if isinstance(value,str) else value for value in prior.admit.__code__.co_consts))
admit=FunctionType(code,namespace,prior.admit.__name__)
if __name__=='__main__':
    control=prior.prior.prior.prior.prior
    parser=control.argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',type=Path);action.add_argument('--admit',action='store_true');args=parser.parse_args()
    if args.prepare is None and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert control.os.environ.get('CUDA_VISIBLE_DEVICES')=='' and control.os.sched_getaffinity(0)==({45} if args.prepare else {46})
        control.resource.setrlimit(control.resource.RLIMIT_AS,(2*2**30,2*2**30));control.signal.alarm(120)
        print(namespace['json'].dumps(prepare(args.prepare.resolve()) if args.prepare else admit()))
