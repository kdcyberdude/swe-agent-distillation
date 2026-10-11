"""Held original first-wave diagnostic with privately repaired no-grad eval guard."""
from pathlib import Path
from types import CodeType,FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-root-v5')
worker=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v6')
HERE,link=prior.HERE,prior.link
def route(code):
    def item(value):
        if isinstance(value,CodeType):return route(value)
        if isinstance(value,tuple):return tuple(item(part) for part in value)
        return value.replace('cost-screen-controller-v5.py','cost-screen-controller-v6.py').replace('parallel-wave-cost-screen-v5','parallel-wave-cost-screen-v6').replace('parallel-wave-diagnostic-v5','parallel-wave-diagnostic-v6') if isinstance(value,str) else value
    return code.replace(co_consts=tuple(item(value) for value in code.co_consts))
inherited_write=FunctionType(route(prior.write.__code__),dict(prior.write.__globals__,worker=worker,__file__=__file__),prior.write.__name__)
def write(path,value):
    if path==worker.PREP:
        value['no_grad_eval_guard_repair']=dict(
            actual_closed_failure='cost5 first selected-call parity: policy.eval plus torch.no_grad rejected by unused-KV training-only guard',
            exact_scope='Private unused-KV binding permits eval only with gradients disabled; all original no-sharing/layer-count/store ownership/finally gates unchanged.',
            original_q_head_objective_schedule_and_collectives_unchanged=True,
            actual_CPU_guard_and_setup_proof=link(HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v6.json'))
        files=[Path(__file__),Path(worker.__file__),HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v6.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v6.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v6.json',
            Path(prior.__file__),HERE/'baseline32k-large-grpo-cycle-cost-screen-worker-v5.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v5.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v5.json']
        value['source_sha256'].update({str(path):link(path)['sha256'] for path in files})
    return inherited_write(path,value)
def route_import(name):
    return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
namespace=dict(prior.namespace,__import__=route_import,write=write)
prepare=FunctionType(prior.prepare.__code__,namespace,prior.prepare.__name__)
replacements={'root-review-v5.json':'root-review-v6.json','manifest-v5.json':'manifest-v6.json'}
code=prior.admit.__code__.replace(co_consts=tuple(replacements.get(value,value) if isinstance(value,str) else value for value in prior.admit.__code__.co_consts))
admit=FunctionType(code,namespace,prior.admit.__name__)
if __name__=='__main__':
    control=prior.prior.prior
    parser=control.argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',type=Path);action.add_argument('--admit',action='store_true');args=parser.parse_args()
    if args.prepare is None and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert control.os.environ.get('CUDA_VISIBLE_DEVICES')=='' and control.os.sched_getaffinity(0)==({45} if args.prepare else {46})
        control.resource.setrlimit(control.resource.RLIMIT_AS,(2*2**30,2*2**30));control.signal.alarm(90)
        print(namespace['json'].dumps(prepare(args.prepare.resolve()) if args.prepare else admit()))
