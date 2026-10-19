"""Test native MLP tail call structure on the actual layer21 control.

The native paired MLP calls its original fallback separately for the final
1024 and468 rows. Preserve all kernels and mandatory native/token byte gates.
"""
import argparse
import builtins
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType,MethodType,SimpleNamespace

try:
    from . import large_sft_actual_local_layer_probe as parent
except ImportError:
    import large_sft_actual_local_layer_probe as parent

REPORTS=[]


@contextmanager
def tail_binding(torch,policy,index):
    module=policy.text_model.layers[index].mlp;old=module.forward
    stats=dict(full_control_calls=0,prefix_rows=30720,tail_calls=[],restored=False)
    REPORTS.append(stats)
    def forward(_module,inputs):
        total=inputs.shape[-2]
        if total!=32212:return old(inputs)
        stats['full_control_calls']+=1
        pieces=[old(inputs[:,:30720])]
        for start in (30720,31744):
            part=inputs[:,start:min(start+1024,total)];stats['tail_calls'].append(part.shape[-2])
            pieces.append(old(part))
        return torch.cat(pieces,dim=-2)
    replacement=MethodType(forward,module);module.forward=replacement
    try:
        yield stats
        assert stats['full_control_calls']==1 and stats['tail_calls']==[1024,468]
    finally:
        assert module.forward is replacement;module.forward=old;stats['restored']=True


def compile_control(original,filename,mode):
    def final(source,filename,mode):
        changed=parent.canonical.parent.layers.stage.fast.local.attention.replace(source,[
            (",execution.binding():",",execution.binding(),_native_tail_binding(torch,policy,plan['layer_index']):",1),
        ])
        return builtins.compile(changed,filename,mode)
    compiler=FunctionType(parent.compile_actual.__code__,{**vars(parent),
        'builtins':SimpleNamespace(compile=final)},'compile_actual')
    return compiler(original,filename,mode)


def run(plan,output):
    local=SimpleNamespace(**{**vars(parent.cached.parent.local),'_native_tail_binding':tail_binding})
    fast_parent=SimpleNamespace(**{**vars(parent.cached.parent),'local':local})
    cached=SimpleNamespace(**{**vars(parent.cached),'parent':fast_parent})
    selected=FunctionType(parent.run.__code__,{**vars(parent),'cached':cached,
        'compile_actual':compile_control,'__doc__':__doc__},'run')
    try:return selected(plan,output)
    finally:
        path=output/'result.json'
        if path.exists():
            report=parent.base.read(path)
            report.update(schema='large_sft_actual_native_local_tail_control_v1',native_MLP_tail_call_structure=REPORTS)
            parent.base.write(path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.base.read(args.plan),args.output)
