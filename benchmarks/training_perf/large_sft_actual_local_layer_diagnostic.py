"""Run token byte diagnostics before the unchanged native-training rejection.

The mandatory native bridge is checked again by the original run function
after token replay. Preserve rejected status and all byte gates; no admission.
"""
import argparse
import builtins
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_actual_local_layer_probe as parent
except ImportError:
    import large_sft_actual_local_layer_probe as parent


def source(original):
    return parent.canonical.parent.layers.stage.fast.local.attention.replace(original,[
        ("        publish();assert report['native_training_bridge']['passed'],'Standalone decoder differs from actual native training VJP'",
         "        publish()  # The original outer run still rejects a failed native bridge after token diagnostics.",1),
        ('report.update(complete=True,passed=True,owned_methods_restored=True,streams_joined=True)',
         "report.update(complete=True,passed=report['native_training_bridge']['passed'],"
         'token_replay_byte_checks_complete=True,owned_methods_restored=True,streams_joined=True)',1),
        ("                publish();assert bits,'Full versus token layer output bytes differ'",
         "                publish()\n                if not bits:_retain_token_tensors(torch,output,f'forward{start}',dict(actual=actual,expected=expected))\n"
         "                assert bits,'Full versus token layer output bytes differ'",1),
        ("            publish();assert bits,'Full versus token layer input-gradient bytes differ'",
         "            publish()\n            if not bits:_retain_token_tensors(torch,output,f'backward{start}',dict(actual=gx,expected=expected))\n"
         "            assert bits,'Full versus token layer input-gradient bytes differ'",1),
        ("        report['LoRA_parameter_checks']=parameter_checks;publish()",
         "        _retain_token_tensors(torch,output,'LoRA_gradients',{name:value for (name,_),value in zip(selected,accumulated)})\n"
         "        report['LoRA_parameter_checks']=parameter_checks;publish()",1),
    ])


def compile_diagnostic(original,filename,mode):
    def final(text,filename,mode):return builtins.compile(source(text),filename,mode)
    compiler=FunctionType(parent.compile_actual.__code__,{**vars(parent),
        'builtins':SimpleNamespace(compile=final)},'compile_actual')
    return compiler(original,filename,mode)


def retain(torch,output,name,tensors):
    from safetensors.torch import save_file
    size=sum(value.numel()*value.element_size() for value in tensors.values());assert 0<size<=32*2**20
    path=output/('token_'+name+'.safetensors');assert not path.exists()
    save_file({key:value.detach().cpu().contiguous() for key,value in tensors.items()},str(path))
    parent.base.write(path.with_suffix('.json'),dict(path=str(path),sha256=parent.base.sha(path),tensor_bytes=size,
        shapes={key:list(value.shape) for key,value in tensors.items()},scope='Actual token diagnostic outputs, before unchanged byte rejection.'))


def run(plan,output):
    local=SimpleNamespace(**{**vars(parent.cached.parent.local),'_retain_token_tensors':retain})
    fast_parent=SimpleNamespace(**{**vars(parent.cached.parent),'local':local})
    cached=SimpleNamespace(**{**vars(parent.cached),'parent':fast_parent})
    selected=FunctionType(parent.run.__code__,{**vars(parent),'cached':cached,
        'compile_actual':compile_diagnostic,'__doc__':__doc__},'run')
    try:return selected(plan,output)
    finally:
        path=output/'result.json'
        if path.exists():
            report=parent.base.read(path)
            report.update(schema='large_sft_actual_native_local_token_diagnostic_v1',diagnostic_only=True,admitted=False)
            parent.base.write(path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.base.read(args.plan),args.output)
