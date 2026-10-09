"""Default-off observation at the actual FSDP local/reduction boundary."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

B_BYTES=49807360
BATCH_SHA='7b41825e25280365bc0e011f4558ce0fd17dfd2bfcefb95f90c6132e45f928c3'


def require(ok,message):
    if not ok:raise ValueError(message)


class CaptureScope:
    def __init__(self,policy,output,rank,arm,torch,group_module):
        self.output,self.rank,self.arm,self.torch=Path(output),rank,arm,torch
        self.group_module=group_module;self.original=group_module.foreach_reduce
        self.signature=inspect.signature(self.original)
        self.modules={id(module):name for name,module in policy.named_modules()}
        self.shapes={name:tuple(p.shape) for name,p in policy.named_parameters() if p.requires_grad}
        require(len(self.shapes)==220 and all(name.endswith(('lora_A.weight','lora_B.weight')) for name in self.shapes),'Original220 adapter names')
        require(sum(__import__('math').prod(shape)*2 for name,shape in self.shapes.items() if name.endswith('lora_B.weight'))==B_BYTES,'Exact original full110 BF16 B byte ledger')
        self.active=False;self.closed=False;self.completed=False;self.step=None
        self.groups=[];self.seen=set();self.B={};self.A=[];self.bytes=0
        def observed(*args,**kwargs):
            if self.active:
                bound=self.signature.bind(*args,**kwargs)
                self.capture(bound.arguments)
            # All original object identities, argument order and arithmetic are retained.
            return self.original(*args,**kwargs)
        self.observed=observed;group_module.foreach_reduce=observed

    def set_step(self,repetition,batch_index,batch_sha256,adapter_sha256,global_targets):
        require(not self.closed and self.group_module.foreach_reduce is self.observed,'Owned capture seam unchanged')
        require(repetition in (0,1),'Only original warmup and first update')
        self.active=repetition==1
        if self.active:
            require(self.step is None and batch_index==0 and batch_sha256==BATCH_SHA
                    and len(adapter_sha256)==64 and global_targets==417,'Actual original update1 after common adapter reset')
            self.step={'repetition':1,'batch_index':0,'batch_sha256':batch_sha256,'preupdate_adapter_sha256':adapter_sha256,
                       'global_target_tokens':global_targets,
                       'objective':'Original global masked-token loss, world6/globaltargets417; original reset and normal Adam unchanged'}

    def capture(self,args):
        torch=self.torch;parameters=args['fsdp_params'];grads=args['unsharded_grads']
        require(len(parameters)==len(grads) and args['orig_dtype']==torch.bfloat16 and args['reduce_dtype'] is None,'Original BF16/no mixed-reduce boundary')
        group={'index':len(self.groups),'original_parameter_order':[],'orig_dtype':str(args['orig_dtype']),
               'reduce_dtype':None,'effective_grad_dtype':'torch.bfloat16','gradient_divide_factor':args['gradient_divide_factor'],
               'reduce_scatter_group_world_size':args['reduce_scatter_group'].size(),'grad_shapes':[],'grad_strides':[]}
        require(group['reduce_scatter_group_world_size']==6,'Original collective allocation')
        for parameter,grad in zip(parameters,grads):
            info=parameter._module_info;name=self.modules[id(info.module)]+'.'+info.param_name
            require(name in self.shapes and name not in self.seen and tuple(grad.shape)==self.shapes[name]
                    and grad.dtype==torch.bfloat16 and grad.device.type=='cuda','Named original full unsharded gradient once per first backward')
            self.seen.add(name);group['original_parameter_order'].append(name);group['grad_shapes'].append(list(grad.shape));group['grad_strides'].append(list(grad.stride()))
            # Copy observations only; no mutation, casts, summation, substitute packing or collective.
            value=grad.detach().to(device='cpu').contiguous()
            require(bool(torch.isfinite(value).all()),'Finite local precollective gradient')
            if name.endswith('lora_A.weight'):
                zero=not bool(value.ne(0).any());require(zero,'Original zero initialB implies zero first local A gradient')
                self.A.append({'name':name,'shape':list(value.shape),'elements':value.numel(),'finite':True,'exact_zero':zero})
            else:
                count=value.numel()*value.element_size();self.bytes+=count
                require(self.bytes<=B_BYTES,'Bounded49,807,360B local B payload')
                self.B[name]=value
            del value
        self.groups.append(group)

    def finish_step(self):
        require(self.active and not self.completed and set(self.shapes)==self.seen
                and len(self.B)==len(self.A)==110 and self.bytes==B_BYTES,'Complete local220 before reduction/packing observations')
        self.active=False
        from safetensors.torch import save_file
        payload=self.output/f'first-local-B-rank{self.rank}.safetensors'
        metadata=self.output/f'first-local-B-rank{self.rank}.json'
        require(not payload.exists() and not metadata.exists(),'New immutable diagnostic output')
        save_file(self.B,str(payload))
        require(payload.stat().st_size<=64*2**20,'Per-rank64MiB retained capture cap')
        with payload.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        with metadata.open('x') as stream:
            json.dump({'schema':'first_local_before_FSDP_foreach_reduce_v1','arm':self.arm,'rank':self.rank,'step':self.step,
                       'phase':'Actual post_backward local accumulation complete, immediately before unchanged foreach_reduce packing/division/collective',
                       'groups':self.groups,'A_finite_zero':self.A,'B_count':110,'B_payload_bytes':self.bytes,
                       'payload':{'path':str(payload),'sha256':digest,'bytes':payload.stat().st_size},
                       'original_foreach_reduce_called_once_per_observed_call':True,'arguments_and_tensors_modified':False,
                       'new_FP32_gradient_accumulation':False,'gradient_precision_changed':False,'performance_qualified':False,
                       'numerical_qualified':False,'training_quality_qualified':False,
                       'scope':'Observer adds CPU copies and synchronizes; diagnostic timings cannot establish speed. Local gradient differences locate a boundary, not absolute error or independent failures on all ranks.'},stream,indent=2,allow_nan=False)
            stream.write('\n')
        require(metadata.stat().st_size<=2**20,'Per-rank1MiB metadata cap')
        self.B.clear();self.completed=True

    def close(self,completed=False):
        require(not self.closed and self.group_module.foreach_reduce is self.observed,'Owned reduction observer restoration')
        self.group_module.foreach_reduce=self.original;self.active=False;self.closed=True
        self.B.clear();self.modules.clear();self.shapes.clear()
        if completed:require(self.completed,'Expected actual first-update local gradient capture completed')

    def finish(self,completed=False):
        try:
            if completed and not self.completed:self.finish_step()
        finally:self.close(completed=False)
        if completed:require(self.completed,'Actual complete first-update local capture')


def install(policy,output,rank,mode,*,root_admitted=False):
    require(root_admitted is True and mode in ('control','candidate') and type(rank) is int and 0<=rank<6,'Default-off explicit root arm/rank admission')
    import torch
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group
    return CaptureScope(policy,output,rank,mode,torch,_fsdp_param_group)


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"dispatch_allowed":false}')
