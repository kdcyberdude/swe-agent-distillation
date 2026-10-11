"""Actual CPU registry/hook restoration and original Q terminal paths; no model."""
from contextlib import nullcontext
import copy
import hashlib
import os
from pathlib import Path
import resource
import tempfile
import time
from types import SimpleNamespace
worker=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v12')
controller=__import__('baseline32k-large-grpo-cycle-cost-screen-controller-v12')
root=__import__('baseline32k-large-grpo-cycle-cost-screen-root-v12')
def main():
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45/no CUDA proof')
    start=time.monotonic();root.calibrated_native()
    prep=copy.deepcopy(worker.read(worker.prior.PREP));prep['operation']=worker.operation()
    plan=copy.deepcopy(prep);plan.update(default_off=False,dispatch_allowed=True,
        root_admission=dict(review={'CPU_contract_only':True},attempt_id='0'*32,admitted=True))
    worker.validate_plan(prep,plan);mutations=0
    for key in worker.operation():
        bad=copy.deepcopy(plan);bad['operation'][key]='MUTATED'
        try:worker.validate_plan(prep,bad)
        except ValueError:mutations+=1
        else:raise AssertionError('Protected operation mutation accepted: '+key)
    worker.require(controller.main.__code__ is controller.prior.main.__code__
        and controller.main.__globals__['WORKER']==worker.ENTRY,'Original controller routes actual worker12')
    worker.require(worker.load is worker.prior.load and worker.screen.__code__ is worker.prior.screen.__code__
        and worker.run.__code__ is worker.prior.run.__code__ and worker.main.__code__ is worker.prior.main.__code__,
        'Original6 body loader/Q-only screen and terminal arithmetic retained')
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as interfaces
    worker.require(not torch.cuda.is_initialized(),'CPU tensor facade only')
    name='gemma_tiled_efficient_training_v4';global_before=dict(interfaces._global_mapping);local_before=dict(interfaces._local_mapping)
    fixture=worker.read(worker.NATIVE_INPUT);control=worker.read(worker.CONTROL/'worker/rank1.parity.json')
    head=worker.read(worker.HEAD_CONTROL/'worker/rank1.head.json')['prespecified_worst_action']
    base=torch.frombuffer(bytearray(bytes.fromhex(head['BF16_hidden_hex'])),dtype=torch.bfloat16).clone().reshape(1,1,5376)
    ids=tuple(fixture['prompt_token_ids'])+(100,)+(0,)*35
    segment=SimpleNamespace(input_ids=ids,action_mask=tuple(i in control['positions'] for i in range(1646)),
        old_logprobs=tuple(control['behavior_logprobs'][control['positions'].index(i)] if i in control['positions'] else None for i in range(1646)))
    key=torch.zeros((1,16,1646,256),dtype=torch.bfloat16);value=torch.zeros_like(key)
    key[0,:,1609,:]=torch.arange(4096,dtype=torch.float32).reshape(16,256).to(torch.bfloat16)
    value[0,:,1609,:]=-key[0,:,1609,:]
    represented=worker.tensor_bytes(torch,torch.cat((key[0,:,1609,:],value[0,:,1609,:]),dim=-1))
    class Embedding(torch.nn.Module):
        def forward(self,ids):return base.expand(1,ids.shape[1],5376).contiguous()
    class Layer(torch.nn.Module):
        layer_idx=0
        def forward(self,hidden):
            answer=interfaces.get_interface(name,None)(self,hidden,key,value,None,scaling=1.,sliding_window=1024)
            worker.require(answer is marker,'Observer returned original backend result without replacement')
            return hidden
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.text_model=torch.nn.Module();self.text_model.embed_tokens=Embedding()
            self.text_model.layers=torch.nn.ModuleList([Layer()]);self.lm_head=None
            self.text_model.config=SimpleNamespace(_attn_implementation=name)
            self.config=SimpleNamespace(final_logit_softcapping=30)
        def forward(self,ids):return self.text_model.layers[0](self.text_model.embed_tokens(ids))
    paths=[];marker=object()
    try:
        for passed in (False,True):
            events=[];policy=Policy();initial=[len(policy.text_model.embed_tokens._forward_hooks),len(policy.text_model.layers[0]._forward_hooks)]
            def backend(module,q,k,v,mask,**kwargs):
                worker.require(k is key and v is value and mask is None and kwargs==dict(scaling=1.,sliding_window=1024),
                    'Original backend receives unchanged same CPU operand objects/arguments')
                events.append('original_backend');return marker
            interfaces[name]=backend
            values=control['behavior_logprobs'] if passed else control['current_logprobs']
            def selected(*args,**kwargs):
                worker.require(kwargs==dict(chunk_size=128,softcap=30),'Original selected-head arguments preserved')
                events.append('original_selected_head_M128');return torch.tensor(values,dtype=torch.float32)
            dist=SimpleNamespace(ReduceOp=SimpleNamespace(MIN='MIN'),all_reduce=lambda *args,**kwargs:events.append('MIN'))
            namespace=dict(torch=torch,dist=dist,time=time,old=SimpleNamespace(resum=SimpleNamespace(selected_logprobs=selected)))
            with tempfile.TemporaryDirectory(prefix='learner-KV-CPUproof-') as temp:
                path=Path(temp)/'rank1.parity.json'
                try:worker.scoped_parity(namespace,policy,segment,True,'cpu',lambda p:nullcontext(),path)
                except ValueError as exc:worker.require(not passed and 'Selected-call parity failed' in str(exc),'Unchanged original rejection')
                else:worker.require(passed,'Original pass facade closes')
                witness=worker.read(path.with_name('rank1.learner-layer0-KV-witness.json'))
                calibration=worker.read(path.with_name('rank1.learner-first-layer-calibration.json'));parity=worker.read(path)
                worker.require(witness['BF16_KV_hex']==represented.hex() and witness['BF16_KV_sha256']==hashlib.sha256(represented).hexdigest()
                    and witness['original_backend_binding_restored'] and witness['actual_original_backend_calls']==1,
                    'Actual CPU KV geometry observer retained row1609 and exact backend restoration')
                worker.require(calibration['learner_observer_calibrated'] is (not passed)
                    and parity['local_selected_call_parity_passed'] is passed and parity['mean_limit']==.02 and parity['max_limit']==.10,
                    'Both control/rejection terminal paths retain original Q evidence before unchanged gate')
                worker.require(events==['original_backend','original_selected_head_M128','MIN','MIN'] and policy.training
                    and interfaces.get_interface(name,None) is backend
                    and [len(policy.text_model.embed_tokens._forward_hooks),len(policy.text_model.layers[0]._forward_hooks)]==initial,
                    'No extra arithmetic/collectives; actual registry/hooks/training state restored')
                paths.append(dict(original_q_pass=passed,observer_control_reproduced=not passed,events=events))
        interfaces._local_mapping.pop(name,None)
        interfaces._global_mapping[name]=backend
        with torch.no_grad(),tempfile.TemporaryDirectory(prefix='learner-KV-global-restore-') as temp:
            with worker.KV_observer(torch,interfaces,name,segment,1,Path(temp)/'rank1.parity.json'):
                worker.require(name in interfaces._local_mapping,'Observer locally overrides actual shared registry')
            worker.require(name not in interfaces._local_mapping and interfaces.get_interface(name,None) is backend,
                'No preexisting local override remains absent after actual cleanup')
    finally:
        interfaces._local_mapping.clear();interfaces._local_mapping.update(local_before)
        interfaces._global_mapping.clear();interfaces._global_mapping.update(global_before)
    worker.require(not torch.cuda.is_initialized() and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=2*2**30,'CPU≤2GiB/no CUDA')
    sources=[Path(__file__).resolve(),worker.ENTRY,Path(controller.__file__).resolve(),Path(root.__file__).resolve(),worker.NATIVE_INPUT,
        worker.NATIVE_KV/'receipt.json',worker.NATIVE_KV/'worker/native-KV-calibration.json']
    proof=dict(passed=True,checked_at_UTC=worker.prior.parity_receipt.__globals__['datetime'].now(worker.prior.parity_receipt.__globals__['timezone'].utc).isoformat(),
        actual_seconds=time.monotonic()-start,CPU_affinity=[45],CUDA_initialized=False,GPU_framework_calls=0,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,protected_operation_mutations=mutations,
        actual_torch_registry_and_hook_pass_reject_restore_paths=paths,
        original_global_and_preexisting_local_backend_bindings_restored=True,full_1646_shape_and_1610_prefix_asserted=True,
        CPU_policy_backend_and_KV_are_geometry_facades_not_actual_model=True,
        CPU_fixture_tail_35tokens_are_placeholders_not_actual_rollout=True,
        actual_GPU_learner_observer_executed=False,numerical_qualified=False,training_quality_qualified=False,
        backward_steps=0,gradient_AVG_executed=False,optimizer_steps=0,
        source_sha256={str(path):worker.sha(path) for path in sources})
    worker.write(worker.HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v12.json',proof)
    print(worker.prior.prior.prior.json.dumps(dict(passed=True,seconds=proof['actual_seconds'])))
if __name__=='__main__':main()
