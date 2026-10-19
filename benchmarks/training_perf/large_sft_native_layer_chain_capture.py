"""Read-only actual decoder roots and gradients from the proven native pilot."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from types import FunctionType,MethodType

try:
    from . import large_sft_native_warm_gradient_capture as original
except ImportError:
    import large_sft_native_warm_gradient_capture as original

base=original.base
LAYERS=(0,5,9,21,27,35,59)
TOKENS=32212


class Capture:
    def __init__(self,torch,output,rank,sources):
        self.torch,self.output,self.rank,self.sources=torch,output,rank,sources
        self.active=True;self.records={};self.hooks=set();self.bytes=0

    def save(self,index,kind,value):
        if not self.active:return
        assert self.rank==2 and index in LAYERS and kind in ('root','incoming','input_gradient')
        assert (index,kind) not in self.records
        assert tuple(value.shape)==(1,TOKENS,5376) and value.dtype==self.torch.bfloat16
        from safetensors.torch import save_file
        size=value.numel()*value.element_size();assert self.bytes+size<=8*2**30
        path=self.output/f'rank2.layer{index}.{kind}.safetensors';assert not path.exists()
        cpu=value.detach().cpu().contiguous().clone();assert bool(self.torch.isfinite(cpu).all())
        save_file({kind:cpu},str(path));del cpu
        self.records[index,kind]=dict(layer=index,kind=kind,path=str(path),sha256=base.sha(path),bytes=size)
        self.bytes+=size

    def call(self,index,function,*args,**kwargs):
        if self.rank!=2 or not self.active:return function(*args,**kwargs)
        hidden=args[0] if args else kwargs['hidden_states']
        if (index,'root') not in self.records:self.save(index,'root',hidden)
        if hidden.requires_grad and (index,'input_gradient') not in self.hooks:
            hidden.register_hook(lambda gradient:self.save(index,'input_gradient',gradient))
            self.hooks.add((index,'input_gradient'))
        output=function(*args,**kwargs)
        if output.requires_grad and (index,'incoming') not in self.hooks:
            output.register_hook(lambda gradient:self.save(index,'incoming',gradient))
            self.hooks.add((index,'incoming'))
        return output

    def close(self):
        self.active=False
        if self.rank!=2:return
        expected={(index,kind) for index in LAYERS for kind in ('root','incoming','input_gradient')
            if index!=0 or kind!='input_gradient'}
        # Frozen embeddings can make the native first root require no VJP.
        assert expected<=set(self.records)<=expected|{(0,'input_gradient')}
        base.write(self.output/'rank2.actual_layer_chain.json',dict(rank=2,document=2,total_tokens=TOKENS,
            layers=list(LAYERS),records=list(self.records.values()),tensor_bytes=self.bytes,
            initial_state='Native warmup at original seed7/B0, before original AVG/clip/Adam',
            source_sha256=self.sources,arithmetic_changed=False,complete=True))


@contextmanager
def factory_binding(factory,capture):
    original_factory=factory.make_policy;restores=[]
    def make_policy(*args,**kwargs):
        policy=original_factory(*args,**kwargs)
        if capture.rank==2:
            for index in LAYERS:
                module=policy.text_model.layers[index];old=module.forward
                def forward(_module,*args,_index=index,_old=old,**kwargs):
                    return capture.call(_index,_old,*args,**kwargs)
                new=MethodType(forward,module);module.forward=new;restores.append((module,old,new))
        return policy
    factory.make_policy=make_policy
    try:yield
    finally:
        assert factory.make_policy is make_policy;factory.make_policy=original_factory
        for module,old,new in reversed(restores):
            assert module.forward is new;module.forward=old


def rank_main(plan,output):
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    import torch
    import qat_bf16_recomputed_policy_v25 as factory
    capture=Capture(torch,output,int(os.environ['LOCAL_RANK']),plan['source_sha256'])
    def gradients(namespace):
        if namespace['repetition']==0:
            original.capture(namespace);capture.close()
    previous=base.capture_local_gradients;base.capture_local_gradients=gradients
    try:
        with factory_binding(factory,capture):return original.parent.rank_main(plan,output)
    finally:
        assert base.capture_local_gradients is gradients;base.capture_local_gradients=previous


def validate_plan(plan):
    checked=original.validate_plan(plan)
    assert plan['capture_actual_layer_chain']==list(LAYERS) and plan['capture_actual_layer_chain_rank']==2
    return checked


main=FunctionType(original.main.__code__,{**vars(original),'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
if __name__=='__main__':main()
