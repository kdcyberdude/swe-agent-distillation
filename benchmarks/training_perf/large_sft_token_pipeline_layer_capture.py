"""Read-only first-Doc2 pipeline layer boundaries; all model gates remain.

Write one BF16 token block at a time to bound extra trainer RAM. Retain
roots/incoming/input derivatives at the same seven native capture layers.
"""
from contextlib import contextmanager
import os
from types import FunctionType,MethodType,SimpleNamespace

try:
    from . import large_sft_checkpoint_scalar_pipeline as parent
except ImportError:
    import large_sft_checkpoint_scalar_pipeline as parent

base=parent.original.base
LAYERS=(0,5,9,21,27,35,59)
TOTAL=32212


class Capture:
    def __init__(self,torch,output,rank,indices,sources):
        self.torch,self.output,self.rank,self.sources=torch,output,rank,sources
        self.indices=tuple(i for i in indices if i in LAYERS)
        self.records={};self.bytes=0;self.restored=False

    def save(self,index,kind,start,value):
        key=(index,kind,start)
        if key in self.records:return
        assert index in self.indices and kind in ('root','incoming','input_gradient')
        end=min(start+1024,TOTAL)
        assert start%1024==0 and tuple(value.shape)==(1,end-start,5376) and value.dtype==self.torch.bfloat16
        size=value.numel()*value.element_size()
        assert self.bytes+size<=len(self.indices)*3*TOTAL*5376*2
        from safetensors.torch import save_file
        path=self.output/f'rank{self.rank}.layer{index}.{kind}.{start}.safetensors';assert not path.exists()
        cpu=value.detach().cpu().contiguous().clone();finite=bool(self.torch.isfinite(cpu).all())
        save_file({kind:cpu},str(path));del cpu
        self.records[key]=dict(layer=index,kind=kind,start=start,end=end,path=str(path),
            sha256=base.sha(path),tensor_bytes=size,finite=finite)
        self.bytes+=size;self.publish()

    def publish(self):
        required={(i,k,s) for i in self.indices for k in ('root','incoming','input_gradient') for s in range(0,TOTAL,1024)}
        base.write(self.output/f'rank{self.rank}.pipeline_layer_capture.json',dict(rank=self.rank,document=2,
            total_tokens=TOTAL,layers=list(self.indices),records=list(self.records.values()),tensor_bytes=self.bytes,
            complete=set(self.records)==required,methods_restored=self.restored,source_sha256=self.sources,
            scope='First Doc2 occurrence before any initial warm clip/Adam. Later duplicate keys are ignored; original values and return objects are unchanged.',
            arithmetic_changed=False,MFU_qualified=False,training_quality_qualified=False))


@contextmanager
def binding(capture,layers):
    restores=[];missing=object()
    for layer in layers:
        if layer.index not in capture.indices:continue
        for kind in ('forward','backward'):
            old=getattr(layer,kind);own=layer.__dict__.get(kind,missing)
            if kind=='forward':
                def wrapped(module,hidden,start,_old=old):
                    if module.total==TOTAL:capture.save(module.index,'root',start,hidden)
                    return _old(hidden,start)
            else:
                def wrapped(module,start,incoming,parameters,_old=old):
                    if module.total==TOTAL:capture.save(module.index,'incoming',start,incoming)
                    result=_old(start,incoming,parameters)
                    if module.total==TOTAL:capture.save(module.index,'input_gradient',start,result[0])
                    return result
            new=MethodType(wrapped,layer);setattr(layer,kind,new);restores.append((layer,kind,own,new))
    try:yield
    finally:
        for layer,kind,own,new in reversed(restores):
            assert getattr(layer,kind) is new
            if own is missing:delattr(layer,kind)
            else:setattr(layer,kind,own)
        capture.restored=True;capture.publish()


def rank_main(plan,output):
    original=parent.rank_main.__globals__['layers'];scopes=[]
    class Stage(original.Stage):
        def __init__(self,torch,policy,indices,native,total,positions,GPU_MLP):
            super().__init__(torch,policy,indices,native,total,positions,GPU_MLP)
            capture=Capture(torch,output,int(os.environ['LOCAL_RANK']),indices,plan['source_sha256'])
            scope=binding(capture,self.layers);scope.__enter__();scopes.append(scope)
    layers=SimpleNamespace(**{**vars(original),'Stage':Stage})
    selected=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'layers':layers},'rank_main')
    try:return selected(plan,output)
    finally:
        for scope in reversed(scopes):scope.__exit__(None,None,None)


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,'__file__':__file__},'main')
main=parent.launch.normalized_main(_main,__file__)
if __name__=='__main__':main()
