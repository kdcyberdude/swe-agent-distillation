"""Read-only RoPE and attention boundaries during native/frozen-forward controls."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_actual_local9_node_capture as nodes
    from . import large_sft_actual_local9_group_forward as frozen
except ImportError:
    import large_sft_actual_local9_node_capture as nodes
    import large_sft_actual_local9_group_forward as frozen

base=nodes.base


class Capture:
    def __init__(self,output):self.output=output;self.records=[];self.seen=set()

    def save(self,name,value):
        if name in self.seen:return
        from safetensors.torch import save_file
        prefix=value.detach()[:,:256] if name=='output' else value.detach()[...,:256,:]
        assert 0<prefix.numel()*prefix.element_size()<=8*2**20
        cpu=prefix.cpu().contiguous().clone()
        path=self.output/f'attention_{name}.safetensors';assert not path.exists()
        save_file({'value':cpu},str(path));self.seen.add(name)
        self.records.append(dict(name=name,path=str(path),sha256=base.sha(path),
            full_shape=list(value.shape),prefix_shape=list(cpu.shape),dtype=str(cpu.dtype)))
        self.publish(False)

    def publish(self,restored):
        if self.output.exists():base.write(self.output/'actual_attention_boundary.json',dict(
            records=self.records,first_call_only=True,first256_tokens_all_heads=True,
            interface_restored=restored,arithmetic_changed=False))


@contextmanager
def binding(capture):
    cls=nodes.parent.actual.production.LocalLayer;original=cls.interface
    own=cls.__dict__.get('interface')
    def interface(self,module,q,k,v,*args,**kwargs):
        for name,value in zip(('cos','sin'),self.positions):capture.save(name,value)
        for name,value in [('q',q),('k',k),('v',v)]:capture.save(name,value)
        result=original(self,module,q,k,v,*args,**kwargs)
        capture.save('output',result[0]);return result
    cls.interface=interface
    try:yield
    finally:
        assert cls.interface is interface
        if own is None:del cls.interface
        else:cls.interface=own
        capture.publish(True)


def run(plan,output):
    capture=Capture(output)
    selected=FunctionType(nodes.run.__code__,{**vars(nodes),
        'parent':frozen if plan['attention_boundary_mode']=='frozen' else nodes.parent},'run')
    assert plan['attention_boundary_mode'] in ('native','frozen')
    with binding(capture):return selected(plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
