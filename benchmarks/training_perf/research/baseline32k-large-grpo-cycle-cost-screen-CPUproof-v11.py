"""Actual passive hooks and original Q gate/cleanup on bounded CPU tensor facades."""
from contextlib import nullcontext
import copy
import hashlib
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace
worker=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v11')
controller=__import__('baseline32k-large-grpo-cycle-cost-screen-controller-v11')
root=__import__('baseline32k-large-grpo-cycle-cost-screen-root-v11')
def main():
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45/no CUDA proof')
    start=time.monotonic()
    prep=copy.deepcopy(worker.read(worker.prior.PREP));prep['operation']=worker.operation()
    plan=copy.deepcopy(prep);plan.update(default_off=False,dispatch_allowed=True,
        root_admission=dict(review={'CPU_contract_only':True},attempt_id='0'*32,admitted=True))
    worker.validate_plan(prep,plan)
    mutations=0
    for key in worker.operation():
        bad=copy.deepcopy(plan);bad['operation'][key]='MUTATED'
        try:worker.validate_plan(prep,bad)
        except ValueError:mutations+=1
        else:raise AssertionError('Protected operation mutation accepted: '+key)
    worker.require(controller.main.__code__ is controller.prior.main.__code__
        and controller.main.__globals__['WORKER']==worker.ENTRY,'Actual unchanged controller routes worker11')
    worker.require(worker.load is worker.prior.load and worker.screen.__code__ is worker.prior.screen.__code__
        and worker.run.__code__ is worker.prior.run.__code__ and worker.main.__code__ is worker.prior.main.__code__,
        'Original6 model loader/Q-only screen/controller arithmetic retained')
    import torch
    worker.require(not torch.cuda.is_initialized(),'CPU tensor facade only; no CUDA initialization')
    fixture=worker.read(worker.NATIVE_INPUT);control=worker.read(worker.CONTROL/'worker/rank1.parity.json')
    head=worker.read(worker.HEAD_CONTROL/'worker/rank1.head.json')['prespecified_worst_action']
    raw=bytes.fromhex(head['BF16_hidden_hex']);base=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).clone().reshape(1,1,5376)
    ids=tuple(fixture['prompt_token_ids'])+(100,)+(0,)*35
    segment=SimpleNamespace(input_ids=ids,action_mask=tuple(i in control['positions'] for i in range(1646)),
        old_logprobs=tuple(control['behavior_logprobs'][control['positions'].index(i)] if i in control['positions'] else None for i in range(1646)))
    class Embedding(torch.nn.Module):
        def forward(self,ids):return base.expand(1,ids.shape[1],5376).contiguous()
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.text_model=torch.nn.Module();self.text_model.embed_tokens=Embedding()
            self.text_model.layers=torch.nn.ModuleList([torch.nn.Identity()]);self.lm_head=None
            self.config=SimpleNamespace(final_logit_softcapping=30)
        def forward(self,ids):return self.text_model.layers[0](self.text_model.embed_tokens(ids))
    paths=[]
    for passed in (False,True):
        events=[];policy=Policy();initial=[len(policy.text_model.embed_tokens._forward_hooks),len(policy.text_model.layers[0]._forward_hooks)]
        values=control['behavior_logprobs'] if passed else control['current_logprobs']
        def selected(*args,**kwargs):
            worker.require(kwargs==dict(chunk_size=128,softcap=30),'Original selected-head arguments preserved')
            events.append('original_selected_head_M128');return torch.tensor(values,dtype=torch.float32)
        dist=SimpleNamespace(ReduceOp=SimpleNamespace(MIN='MIN'),all_reduce=lambda *args,**kwargs:events.append('MIN'))
        namespace=dict(torch=torch,dist=dist,time=time,old=SimpleNamespace(resum=SimpleNamespace(selected_logprobs=selected)))
        with tempfile.TemporaryDirectory(prefix='native-learner-passive-CPUproof-') as temp:
            path=Path(temp)/'rank1.parity.json'
            try:worker.scoped_parity(namespace,policy,segment,True,'cpu',lambda p:nullcontext(),path)
            except ValueError as exc:
                worker.require(not passed and 'Selected-call parity failed' in str(exc),'Original unchanged rejection')
            else:worker.require(passed,'Original pass fixture closes')
            witness=worker.read(path.with_name('rank1.learner-first-layer-witness.json'))
            calibration=worker.read(path.with_name('rank1.learner-first-layer-calibration.json'))
            parity=worker.read(path)
            worker.require(witness['original_full_input_tokens']==1646 and witness['prediction_position']==1609
                and witness['observer_calls']==[0,1] and witness['all_hooks_removed'],'Actual forward hooks capture original full-row boundary and restore')
            worker.require(calibration['learner_observer_calibrated'] is (not passed)
                and calibration['final_hidden_matches_original'],'Control/altered-q paths retain observation before original gate')
            worker.require(parity['local_selected_call_parity_passed'] is passed and parity['mean_limit']==.02
                and parity['max_limit']==.10,'Original q evidence and thresholds retained')
            worker.require(events==['original_selected_head_M128','MIN','MIN'] and policy.training
                and [len(policy.text_model.embed_tokens._forward_hooks),len(policy.text_model.layers[0]._forward_hooks)]==initial,
                'No extra head arithmetic/collectives; training state and hooks restored')
            paths.append(dict(original_q_pass=passed,observer_control_reproduced=not passed,events=events))
    worker.require(not torch.cuda.is_initialized() and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=2*2**30,
        'CPU≤2GiB/no CUDA/no model construction')
    sources=[Path(__file__).resolve(),worker.ENTRY,Path(controller.__file__).resolve(),Path(root.__file__).resolve(),
        worker.NATIVE_INPUT,worker.CONTROL/'worker/rank1.parity.json',worker.HEAD_CONTROL/'worker/rank1.head.json']
    proof=dict(passed=True,checked_at_UTC=worker.prior.parity_receipt.__globals__['datetime'].now(worker.prior.parity_receipt.__globals__['timezone'].utc).isoformat(),
        actual_seconds=time.monotonic()-start,CPU_affinity=[45],CUDA_initialized=False,GPU_framework_calls=0,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,protected_operation_mutations=mutations,
        actual_torch_hook_pass_rejection_cleanup_paths=paths,full_1646_shape_and_1610_prefix_asserted=True,
        CPU_policy_is_tensor_facade_not_actual_model=True,CPU_fixture_tail_35tokens_are_placeholders_not_actual_rollout=True,
        actual_GPU_native_or_learner_observer_executed=False,numerical_qualified=False,training_quality_qualified=False,
        backward_steps=0,gradient_AVG_executed=False,optimizer_steps=0,
        source_sha256={str(path):worker.sha(path) for path in sources})
    worker.write(HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v11.json',proof)
    print(worker.prior.prior.json.dumps(dict(passed=True,seconds=proof['actual_seconds'])))
HERE=worker.HERE
if __name__=='__main__':main()
