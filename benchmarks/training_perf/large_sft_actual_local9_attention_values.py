"""Exact-input native attention values; original attention/stream VJPs remain.

Diagnostic only. Joined frozen projection replay is admitted separately.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path

try:
    from . import large_sft_actual_local9_architecture_probe as native
    from . import large_sft_actual_local9_group_forward as frozen
except ImportError:
    import large_sft_actual_local9_architecture_probe as native
    import large_sft_actual_local9_group_forward as frozen

base=native.actual.base


class Values:
    def __init__(self,torch,output,reference=None):
        self.torch,self.output,self.reference=torch,output,reference
        self.saved=None;self.data=None;self.calls={};self.misses=0;self.restored=False
        if reference is not None:
            assert base.sha(reference['path'])==reference['sha256']
            record=base.read(reference['path']);assert record['complete'] and record['capture']
            self.saved=record['data'];assert base.sha(self.saved['path'])==self.saved['sha256']
            from safetensors.torch import load_file
            self.data=load_file(self.saved['path'])
        class ForwardValue(torch.autograd.Function):
            @staticmethod
            def forward(ctx,computed,cached):return cached
            @staticmethod
            def backward(ctx,incoming):return incoming,None
        self.value=ForwardValue.apply

    def capture(self,q,k,v,result):
        if self.saved is not None:return
        tensors=dict(q=q,k=k,v=v,output=result)
        size=sum(x.numel()*x.element_size() for x in tensors.values())
        assert size<=2*2**30 and q.shape[2]==k.shape[2]==v.shape[2]==result.shape[1]
        assert tuple(result.shape)==(q.shape[0],q.shape[2],q.shape[1],q.shape[3])
        from safetensors.torch import save_file
        path=self.output/'native_attention_values.safetensors';assert not path.exists()
        save_file({name:x.detach().cpu().contiguous().clone() for name,x in tensors.items()},str(path))
        self.saved=dict(path=str(path),sha256=base.sha(path),tensor_bytes=size)
        self.publish(False)

    def verify(self,mode,start,q,k,v):
        torch=self.torch;end=start+q.shape[2]
        for name,value in [('q',q),('k',k),('v',v)]:
            cpu=value.detach().cpu().contiguous();expected=self.data[name][:,:,start:end].contiguous()
            assert cpu.shape==expected.shape and cpu.dtype==expected.dtype==torch.bfloat16
            if not torch.equal(cpu.view(torch.int16),expected.view(torch.int16)):
                self.misses+=1
                from safetensors.torch import save_file
                flat,other=cpu.reshape(-1),expected.reshape(-1)
                for offset in range(0,flat.numel(),2**16):
                    a,b=flat[offset:offset+2**16],other[offset:offset+2**16]
                    if not torch.equal(a.view(torch.int16),b.view(torch.int16)):break
                path=self.output/'attention_input_miss.safetensors';assert not path.exists()
                save_file(dict(actual=a,expected=b),str(path))
                base.write(self.output/'attention_input_miss.json',dict(name=name,mode=mode,start=start,end=end,
                    full_shape=list(cpu.shape),flat_offset=offset,path=str(path),sha256=base.sha(path)))
                raise AssertionError('Attention replay requires exact represented native Q/K/V')
        return self.data['output'][:,start:end]

    def publish(self,complete):
        if self.output.exists():base.write(self.output/'attention_value_cache.json',dict(
            capture=self.reference is None,complete=complete,data=self.saved,reference=self.reference,
            calls=self.calls,misses=self.misses,interface_restored=self.restored,
            exact_represented_input_required=True,original_attention_and_stream_backward_unchanged=True,
            MFU_qualified=False,training_quality_qualified=False))


@contextmanager
def binding(values):
    cls=native.actual.production.LocalLayer;original=cls.interface;own=cls.__dict__.get('interface')
    def interface(self,module,q,k,v,*args,**kwargs):
        mode=self.mode;start=0 if mode=='control' else self.start
        values.calls[mode]=values.calls.get(mode,0)+1
        expected=values.verify(mode,start,q,k,v) if values.reference is not None else None
        result=original(self,module,q,k,v,*args,**kwargs)
        if values.reference is None:
            if mode=='control':values.capture(q,k,v,result[0])
            return result
        cached=expected.to(device=result[0].device)
        assert cached.shape==result[0].shape and cached.dtype==result[0].dtype
        return values.value(result[0],cached),result[1]
    cls.interface=interface
    try:yield
    finally:
        assert cls.interface is interface
        if own is None:del cls.interface
        else:cls.interface=own
        values.restored=True


def run(plan,output):
    import torch
    reference=plan.get('attention_value_reference')
    assert plan['physical_gpu']==(2 if reference is None else 0)
    values=Values(torch,output,reference)
    try:
        with binding(values):return (native if reference is None else frozen).run(plan,output)
    finally:
        path=output/'result.json';report=base.read(path) if path.exists() else {}
        values.publish(bool(report.get('complete')) and not values.misses)
        if path.exists():
            report.update(attention_value_cache='attention_value_cache.json',attention_interface_restored=values.restored,
                original_attention_and_stream_backward_unchanged=True)
            base.write(path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
