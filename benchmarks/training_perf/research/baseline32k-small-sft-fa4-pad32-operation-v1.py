"""Candidate-only future padding of earned FA4 operands; no math/tolerance change."""
from types import SimpleNamespace

base=__import__('baseline32k-small-sft-fa4-local32k-operation-v1')
TOKENS=base.TOKENS
PADDED_T=((TOKENS+31)//32)*32
PAD=PADDED_T-TOKENS
LIMITS=base.LIMITS
POLICY=dict(base.POLICY,qualification='Retained shape/padding cause diagnostic only; training/performance held')
PARAMETERS=base.PARAMETERS
native_mask=base.native_mask
workspace_bound=base.workspace_bound


def configure(binding,deadline,*,output=None,enabled=False):
    if enabled is not True:raise ValueError('Explicit retained-input future-padding diagnostic required')
    if (TOKENS,PADDED_T,PAD)!=(32212,32224,12):raise ValueError('Exact12future rows within32K')
    executions=[]
    def padded(q,k,v,**parameters):
        if parameters!=PARAMETERS:raise ValueError('Unchanged FA4 scale/causal/window/GQA/precision contract')
        if [tuple(t.shape) for t in (q,k,v)]!=[(1,TOKENS,8,256),(1,TOKENS,1,256),(1,TOKENS,1,256)]:
            raise ValueError('Exact earned original BTHD operands')
        # Only this candidate creates future rows; native/FP32 keep original tensors.
        torch=current['torch']
        extended=tuple(torch.cat((t,torch.zeros((1,PAD,t.shape[2],256),dtype=t.dtype,device=t.device)),dim=1) for t in (q,k,v))
        row=dict(execution=len(executions),original_tokens=TOKENS,physical_tokens=PADDED_T,gradient_tail={})
        executions.append(row)
        def hook(name):
            def observe(gradient):
                tail=gradient[:,TOKENS:]
                finite=bool(torch.isfinite(tail).all().item())
                nonzero=int(torch.count_nonzero(tail).item())
                row['gradient_tail'][name]=dict(shape=list(tail.shape),dtype=str(tail.dtype),finite=finite,
                    nonzero_coordinates=nonzero,zero=finite and nonzero==0,gradient_returned_unchanged=True)
                return gradient
            return observe
        for name,t in zip(('dQ','dK','dV'),extended):t.register_hook(hook(name))
        answer=binding.flash_attn_func(*extended,**parameters)
        if not isinstance(answer,tuple) or len(answer)!=2 or tuple(answer[0].shape)!=(1,PADDED_T,8,256):
            raise ValueError('Actual fullpadded FA4 public output contract')
        # Capture actual narrow-backward incoming before the unchanged FA4 VJP.
        def incoming_hook(gradient):
            tail=gradient[:,TOKENS:]
            finite=bool(torch.isfinite(tail).all().item());nonzero=int(torch.count_nonzero(tail).item())
            row['incoming_future_tail']=dict(shape=list(tail.shape),finite=finite,nonzero_coordinates=nonzero,
                zero=finite and nonzero==0,gradient_returned_unchanged=True)
            return gradient
        answer[0].register_hook(incoming_hook)
        # Narrow's backward fills the12future output rows with actual zero incoming.
        return answer[0][:,:TOKENS],answer[1]
    current={}
    original=base.configure(SimpleNamespace(flash_attn_func=padded),deadline,enabled=True)
    original.run.__globals__['POLICY']=POLICY
    def run(torch,query,key,value,incoming,mask,*,enabled=False):
        if enabled is not True:raise ValueError('Explicit actual pad32 operation required')
        if executions:raise ValueError('One complete operation run per private binding')
        current['torch']=torch
        result=original.run(torch,query,key,value,incoming,mask,enabled=True)
        passed=(len(executions)==2 and all(set(row['gradient_tail'])=={'dQ','dK','dV'} and
            row.get('incoming_future_tail',{}).get('zero') is True and
            all(value['zero'] for value in row['gradient_tail'].values()) for row in executions))
        result.update(schema='current32K_local_FA4_future_pad32_complete_VJP_diagnostic_v1',
            padding=dict(original_tokens=TOKENS,physical_tokens=PADDED_T,future_zero_rows=PAD,
                original_inputs_and_incoming_unchanged=True,padding_counted_as_useful_work=False,
                native_and_FP32_original_shape=True,valid_prefix_outputs_and_gradients_only=True,
                tail_gradient_evidence=executions,all_new_gradient_rows_exact_zero=passed),
            training_quality_qualified=False,current32K_performance_qualified=False,
            scope='Candidate-only12future zero rows; originalnative/FP32 and alloldprefix comparisons unchanged. Shape-cause diagnostic; no training/timing/MFU promotion.')
        if not passed:
            if output is not None:
                __import__('baseline32k-small-sft-fa4-local32k-worker-v1').write(output/'pad32.zero-gate-failure.json',result)
            raise ValueError('All12new dQ/dK/dV rows must be finite/exactzero; retained evidence before rejection')
        return result
    return SimpleNamespace(run=run,POLICY=POLICY,LIMITS=LIMITS,native_mask=native_mask,
        workspace_bound=workspace_bound,padding_evidence=executions)


if __name__=='__main__':print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
