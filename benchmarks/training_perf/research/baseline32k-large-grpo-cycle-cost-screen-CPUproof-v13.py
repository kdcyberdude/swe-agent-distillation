"""Actual earned registration and resident binding order with CPU operand facades."""
import ast
from contextlib import contextmanager
import copy
import hashlib
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace
worker=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v13')
controller=__import__('baseline32k-large-grpo-cycle-cost-screen-controller-v13')
root=__import__('baseline32k-large-grpo-cycle-cost-screen-root-v14')
capacity=__import__('baseline32k-large-grpo-capacity-worker-v2')
def main():
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45/no CUDA proof')
    start=time.monotonic();root.prior.calibrated_native()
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
        and controller.main.__globals__['WORKER']==worker.ENTRY and worker.load is worker.prior.load,
        'Original controller and original6 model-loader arithmetic preserved')
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as interfaces
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as masks
    worker.require(not torch.cuda.is_initialized(),'CPU operands/registry only')
    sys.path.insert(0,str(worker.ROOT/'grpo_workstation_lab/adapters'))
    import gemma_tiled_efficient_training_v8 as attention
    global_before=dict(interfaces._global_mapping);local_before=dict(interfaces._local_mapping)
    mask_global_before=dict(masks._global_mapping);mask_local_before=dict(masks._local_mapping)
    flags=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    torch.use_deterministic_algorithms(False,warn_only=False)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    factory_path=worker.ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v9.py'
    tree=ast.parse(factory_path.read_text());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='make_policy')
    fixture=worker.read(worker.NATIVE_INPUT);control=worker.read(worker.CONTROL/'worker/rank1.parity.json')
    head=worker.read(worker.HEAD_CONTROL/'worker/rank1.head.json')['prespecified_worst_action']
    base=torch.frombuffer(bytearray(bytes.fromhex(head['BF16_hidden_hex'])),dtype=torch.bfloat16).clone().reshape(1,1,5376)
    ids=tuple(fixture['prompt_token_ids'])+(100,)+(0,)*35
    segment=SimpleNamespace(input_ids=ids,action_mask=tuple(i in control['positions'] for i in range(1646)),
        old_logprobs=tuple(control['behavior_logprobs'][control['positions'].index(i)] if i in control['positions'] else None for i in range(1646)))
    key=torch.zeros((1,16,1646,256),dtype=torch.bfloat16);value=torch.zeros_like(key)
    key[0,:,1609,:]=torch.arange(4096,dtype=torch.float32).reshape(16,256).to(torch.bfloat16);value[0,:,1609,:]=-key[0,:,1609,:]
    query=torch.zeros((1,32,1646,256),dtype=torch.bfloat16)
    represented=worker.tensor_bytes(torch,torch.cat((key[0,:,1609,:],value[0,:,1609,:]),dim=-1))
    events=[]
    class Core:
        def forward(self,q,k,v,window):
            worker.require(q is query and k is key and v is value and window==1024,'Actual resident binder receives same represented operand objects')
            worker.require(torch.are_deterministic_algorithms_enabled(),'Actual resident strict forward flags')
            events.append('actual_resident_centered_forward_CPU_core_facade');return q
        def vjp(self,*args):raise AssertionError('No backward diagnostic')
    candidate=SimpleNamespace(LENGTHS=range(2,32769),create=lambda torch,enabled:Core())
    class Embedding(torch.nn.Module):
        def forward(self,ids):return base.expand(1,ids.shape[1],5376).contiguous()
    class Layer(torch.nn.Module):
        layer_idx=0;sliding_window=1024;is_causal=True;num_key_value_groups=2
        def forward(self,hidden):
            answer=interfaces.get_interface(attention.NAME,None)(self,query,key,value,attention.TrainingMask(1646,1024),scaling=1.)
            worker.require(answer[1] is None and answer[0].data_ptr()==query.data_ptr(),'Original resident backend result returned unchanged')
            return hidden
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.config=SimpleNamespace(final_logit_softcapping=30,_attn_implementation=None)
            self.text_model=torch.nn.Module();self.text_model.config=self.config;self.text_model.embed_tokens=Embedding()
            self.text_model.layers=torch.nn.ModuleList([Layer()]);self.lm_head=None
        def forward(self,ids):return self.text_model.layers[0](self.text_model.embed_tokens(ids))
    paths=[]
    try:
        for passed in (False,True):
            events.clear();policy=Policy()
            namespace=dict(previous=SimpleNamespace(make_policy=lambda base:policy),attention=attention)
            exec(compile(ast.Module(body=[function],type_ignores=[]),str(factory_path),'exec'),namespace)
            worker.require(namespace['make_policy']('CPU_metadata_only') is policy
                and policy.text_model.config._attn_implementation==attention.NAME
                and interfaces.get_interface(attention.NAME,None) is attention.tiled_attention_forward,
                'Actual factory9 registration and config assignment select v8, not its internal v4 kernel')
            @contextmanager
            def execution(target):
                events.append('original_execution_entry')
                with capacity.attention_binding(torch,attention,interfaces,candidate) as (core,calls):
                    events.append('actual_original_resident_binding_registered')
                    yield
                    worker.require(attention.NAME not in interfaces._local_mapping
                        and calls['forward']=={'local':1,'global':0} and calls['backward']=={'local':0,'global':0},
                        'Observer locally restored before original resident exit identity guard')
                    events.append('local_observer_restored_before_original_exit')
                worker.require(interfaces.get_interface(attention.NAME,None) is attention.tiled_attention_forward,'Original resident registry restored')
                events.append('original_execution_exit')
            values=control['behavior_logprobs'] if passed else control['current_logprobs']
            def selected(*args,**kwargs):
                worker.require(kwargs==dict(chunk_size=128,softcap=30),'Original selected head preserved')
                events.append('original_selected_head_M128');return torch.tensor(values,dtype=torch.float32)
            dist=SimpleNamespace(ReduceOp=SimpleNamespace(MIN='MIN'),all_reduce=lambda *args,**kwargs:events.append('MIN'))
            scope=dict(torch=torch,dist=dist,time=time,old=SimpleNamespace(resum=SimpleNamespace(selected_logprobs=selected)))
            with tempfile.TemporaryDirectory(prefix='learner-resident-KV-CPUproof-') as temp:
                path=Path(temp)/'rank1.parity.json'
                try:worker.scoped_parity(scope,policy,segment,True,'cpu',execution,path)
                except ValueError as exc:worker.require(not passed and 'Selected-call parity failed' in str(exc),'Unchanged original Q rejection')
                else:worker.require(passed,'Original Q-pass facade closes')
                witness=worker.read(path.with_name('rank1.learner-layer0-KV-witness.json'))
                calibration=worker.read(path.with_name('rank1.learner-first-layer-calibration.json'));parity=worker.read(path)
                worker.require(witness['BF16_KV_hex']==represented.hex() and witness['original_backend_binding_restored']
                    and witness['actual_backend_name']==attention.NAME and witness['actual_original_backend_calls']==1,
                    'Same full1646 row1609 KV observed inside actual resident binding')
                worker.require(calibration['learner_observer_calibrated'] is (not passed)
                    and parity['local_selected_call_parity_passed'] is passed and parity['mean_limit']==.02 and parity['max_limit']==.10,
                    'Original controls/gates and pre-rejection evidence retained')
                expected=['original_execution_entry','actual_original_resident_binding_registered',
                    'actual_resident_centered_forward_CPU_core_facade','local_observer_restored_before_original_exit',
                    'original_execution_exit','original_selected_head_M128','MIN','MIN']
                worker.require(events==expected and policy.training and not policy.text_model.embed_tokens._forward_hooks
                    and not policy.text_model.layers[0]._forward_hooks,'Actual binding order, no extra collectives, hook cleanup: '+repr(events))
                paths.append(dict(original_q_pass=passed,observer_control_reproduced=not passed,events=list(events)))
    finally:
        interfaces._global_mapping.clear();interfaces._global_mapping.update(global_before)
        interfaces._local_mapping.clear();interfaces._local_mapping.update(local_before)
        masks._global_mapping.clear();masks._global_mapping.update(mask_global_before)
        masks._local_mapping.clear();masks._local_mapping.update(mask_local_before)
        torch.use_deterministic_algorithms(flags[0],warn_only=flags[1]);torch.backends.cuda.matmul.allow_tf32=flags[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flags[3];torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=flags[4]
    worker.require(not torch.cuda.is_initialized() and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=2*2**30,'CPU≤2GiB/no CUDA')
    sources=[Path(__file__).resolve(),worker.ENTRY,Path(controller.__file__).resolve(),Path(root.__file__).resolve(),
        Path(capacity.__file__).resolve(),factory_path,Path(attention.__file__).resolve(),worker.NATIVE_INPUT]
    proof=dict(passed=True,checked_at_UTC=worker.prior.parity_receipt.__globals__['datetime'].now(worker.prior.parity_receipt.__globals__['timezone'].utc).isoformat(),
        actual_seconds=time.monotonic()-start,CPU_affinity=[45],CUDA_initialized=False,GPU_framework_calls=0,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,protected_operation_mutations=mutations,
        actual_factory9_NAME_registration_config_assignment=True,actual_capacity_attention_binding_and_forward_dispatch=True,
        original_resident_context_order_and_cleanup_paths=paths,actual_GPU_learner_observer_executed=False,
        CPU_core_and_policy_are_operand_geometry_facades_not_actual_model=True,
        CPU_fixture_tail_35tokens_are_placeholders_not_actual_rollout=True,numerical_qualified=False,training_quality_qualified=False,
        backward_steps=0,gradient_AVG_executed=False,optimizer_steps=0,
        source_sha256={str(p):worker.sha(p) for p in sources})
    worker.write(worker.HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v13.json',proof)
    print(worker.prior.prior.prior.prior.json.dumps(dict(passed=True,seconds=proof['actual_seconds'])))
if __name__=='__main__':main()
