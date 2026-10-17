"""Read-only first-call BF16 module prefixes inside actual layer9 controls."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

try:
    from . import large_sft_actual_local9_architecture_probe as parent
except ImportError:
    import large_sft_actual_local9_architecture_probe as parent

base=parent.actual.base


class Capture:
    def __init__(self,torch,output):
        self.torch,self.output=torch,output
        self.records=[];self.seen=set();self.bytes=0;self.handles=[]

    def save(self,name,kind,value):
        if (name,kind) in self.seen or not isinstance(value,self.torch.Tensor):return
        if value.dtype!=self.torch.bfloat16 or value.ndim<2:return
        # Slice before copying: never flatten a full noncontiguous CUDA tensor.
        index=(0,)*(value.ndim-2)+(slice(0,256),slice(None))
        cpu=value.detach()[index].cpu().contiguous().clone()
        size=cpu.numel()*cpu.element_size();assert 0<size<=64*2**20 and self.bytes+size<=2**30
        from safetensors.torch import save_file
        path=self.output/f'node{len(self.records):03d}.safetensors';assert not path.exists()
        save_file({'value':cpu},str(path));self.seen.add((name,kind));self.bytes+=size
        self.records.append(dict(name=name,kind=kind,path=str(path),sha256=base.sha(path),
            full_shape=list(value.shape),prefix_shape=list(cpu.shape),tensor_bytes=size))
        self.publish(False)

    def publish(self,closed):
        if not self.output.exists():return
        base.write(self.output/'actual_layer9_node_prefixes.json',dict(records=self.records,tensor_bytes=self.bytes,
            layer=9,first_call_only=True,prefix_rows=256,hooks_removed=closed,arithmetic_changed=False))

    @contextmanager
    def binding(self,module):
        for name,child in module.named_modules():
            if not name:continue
            def before(module,args,_name=name):
                if args:self.save(_name,'input',args[0])
            def after(module,args,result,_name=name):self.save(_name,'output',result)
            self.handles.extend([child.register_forward_pre_hook(before),child.register_forward_hook(after)])
        try:yield
        finally:
            for handle in reversed(self.handles):handle.remove()
            self.handles.clear();self.publish(True)


@contextmanager
def factory_binding(factory,capture):
    original=factory.make_policy;scope=None
    def make_policy(*args,**kwargs):
        nonlocal scope
        assert scope is None
        policy=original(*args,**kwargs);scope=capture.binding(policy.text_model.layers[9]);scope.__enter__()
        return policy
    factory.make_policy=make_policy
    try:yield
    finally:
        assert factory.make_policy is make_policy;factory.make_policy=original
        if scope is not None:scope.__exit__(None,None,None)


def run(plan,output):
    import torch
    assert not torch.cuda.is_initialized()
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    import qat_bf16_recomputed_policy_v25 as factory
    assert not torch.cuda.is_initialized()
    capture=Capture(torch,output)
    try:
        with factory_binding(factory,capture):return parent.run(plan,output)
    finally:
        path=output/'result.json'
        if path.exists():
            report=base.read(path);report.update(node_prefix_capture='actual_layer9_node_prefixes.json',
                node_prefix_bytes=capture.bytes,node_hooks_removed=not capture.handles)
            base.write(path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
