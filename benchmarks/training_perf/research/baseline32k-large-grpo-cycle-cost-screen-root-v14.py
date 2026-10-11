"""Held metadata repair for the original resident attention8 KV observer."""
import argparse
import os
from pathlib import Path
import resource
import signal
from types import CodeType,FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-root-v12')
worker=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v13')
HERE,link=prior.HERE,prior.link
def route(code):
    def item(value):
        if isinstance(value,CodeType):return route(value)
        if isinstance(value,tuple):return tuple(item(part) for part in value)
        return value.replace('cost-screen-controller-v12.py','cost-screen-controller-v13.py').replace(
            'first-wave-passive-learner-KV-q-diagnostic-v12','first-wave-passive-learner-KV-q-diagnostic-v13') if isinstance(value,str) else value
    return code.replace(co_consts=tuple(item(value) for value in code.co_consts))
raw_write=prior.raw_write
def final_write(path,value):
    if path==worker.PREP:
        value['decision']='Capture actual full1646 learner K/V inside original resident execution after attention8 registration; preserve original backend and q/head/hidden controls before native correspondence.'
        value['cost_decision']='300s all-six no-grad retained-input observer. Actual12 failed before forward because v4 was a kernel implementation, not the registered v8 backend. No earned rollout rerun or mathematical change.'
        value['passive_learner_KV_observer'].update(original_backend='gemma_tiled_efficient_training_v8',
            binding_order='Original execution entry, then local observer, forward, local observer restore, original execution exit.',
            pre_execution_backend_never_delegated=True)
        value['passive_temporal_observation']['scope']='Six original first-wave no-grad forwards; no sustained MFU/update/full-cycle result.'
    return raw_write(path,value)
inherited_helpers=dict(prior.inherited_helpers,write=final_write)
inherited_write=FunctionType(route(prior.inherited_write.__code__),dict(prior.inherited_write.__globals__,worker=worker,
    helpers=inherited_helpers,__file__=__file__),prior.inherited_write.__name__)
parent_write=FunctionType(prior.write.__code__,dict(prior.write.__globals__,worker=worker,inherited_write=inherited_write,__file__=__file__),prior.write.__name__)
read=FunctionType(prior.read.__code__,dict(prior.read.__globals__,worker=worker),prior.read.__name__)
def write(path,value):
    if path==worker.PREP:
        paths=[Path(__file__).resolve(),worker.ENTRY,HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v13.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v13.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v13.json',
            Path(prior.__file__).resolve(),prior.worker.ENTRY,HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v12.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v12.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v12.json',
            prior.worker.PREP,HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v5.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v6.py',HERE/'baseline32k-large-grpo-capacity-worker-v2.py',
            worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/utils/generic.py',
            worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py',
            worker.ROOT/'grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v8.py',
            worker.ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v9.py',
            worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-wave-passive-learner-KV-q-diagnostic-v12/receipt.json']
        value['source_sha256'].update({str(p):link(p)['sha256'] for p in paths})
    return parent_write(path,value)
def route_import(name):return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
namespace=dict(prior.namespace,__import__=route_import,read=read,write=write)
prepare=FunctionType(prior.prepare.__code__,namespace,prior.prepare.__name__)
replacements={'root-review-v12.json':'root-review-v14.json','manifest-v12.json':'manifest-v14.json'}
code=prior.original_admit.__code__.replace(co_consts=tuple(replacements.get(value,value) if isinstance(value,str) else value for value in prior.original_admit.__code__.co_consts))
original_admit=FunctionType(code,namespace,prior.original_admit.__name__)
def admit():
    prior.calibrated_native()
    return original_admit()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',type=Path);action.add_argument('--admit',action='store_true');args=parser.parse_args()
    if args.prepare is None and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46})
        resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));signal.alarm(120)
        print(namespace['json'].dumps(prepare(args.prepare.resolve()) if args.prepare else admit()))
