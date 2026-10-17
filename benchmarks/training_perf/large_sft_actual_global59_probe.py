"""Actual native Doc2 global59 operands versus its four-KV token provider.

The original training VJP shares a KV group with a peer GPU. Report that
native correspondence separately; keep its rejection after token diagnostics.
"""
import argparse
import builtins
from functools import partial
import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_actual_local_layer_probe as actual
    from . import large_sft_actual_local_layer_diagnostic as diagnostic
except ImportError:
    import large_sft_actual_local_layer_probe as actual
    import large_sft_actual_local_layer_diagnostic as diagnostic

base=actual.base
replace=actual.canonical.parent.layers.stage.fast.local.attention.replace
_scope=dict(vars(actual))
exec(compile(replace(inspect.getsource(actual.verify_case),[
    ("data['layer'] in (21,27)","data['layer']==59",1),
]),__file__+':actual_global_case','exec'),_scope)
verify_case=_scope['verify_case']
exec(compile(replace(inspect.getsource(actual.bridge),[('assert len(rows)==4','assert len(rows)==2',1)]),
    __file__+':two_global_LoRA_gradients','exec'),_scope)
bridge=_scope['bridge']


def source(original):
    return replace(original,[
        ("value=torch.full(target.shape,.001,dtype=torch.float32)","value=torch.zeros(target.shape,dtype=torch.float32)",1),
        ("root=reader.get_tensor('model.language_model.embed_tokens.weight').index_select(0,ids).cuda().unsqueeze(0)",
         "root=_actual_case.load_tensor(plan,'root').cuda()",1),
        ('    root=root*policy.text_model.embed_tokens.embed_scale\n','    # Actual native decoder input.\n',1),
        ("incoming=(torch.randn(root.shape,generator=torch.Generator(device='cpu').manual_seed(731),dtype=torch.bfloat16)*.001).cuda()",
         "incoming=_actual_case.load_tensor(plan,'incoming').cuda()",1),
        ('LoRA_B_operation_override=.001','LoRA_B_operation_override=0.',1),
        ('    def publish():\n',"    report['initial_adapter_sha256']=_actual_case.adapter_digest(torch,policy,plan)\n    def publish():\n",1),
        ('        publish();del x,expected_y,expected_gx,expected_gp',
         "        report['native_training_bridge']=_actual_case.bridge(torch,plan,expected_gx,selected,expected_gp)\n"
         "        publish();assert report['native_training_bridge']['passed'],'Standalone decoder differs from actual native training VJP'\n"
         '        del x,expected_y,expected_gx,expected_gp',1),
    ])


def compile_actual(original,filename,mode):
    def final(text,filename,mode):return builtins.compile(diagnostic.source(source(text)),filename,mode)
    compiler=FunctionType(actual.canonical.probe_compile.__code__,{**vars(actual.canonical),
        'builtins':SimpleNamespace(compile=final)},'probe_compile')
    return compiler(original,filename,mode)


def run(plan,output):
    verify_case(plan);actual.diagnostics.verify_checkpoint(plan['checkpoint_identity'])
    helper=SimpleNamespace(load_tensor=actual.load_tensor,adapter_digest=actual.adapter_digest,bridge=bridge)
    local=SimpleNamespace(**{**vars(actual.cached.parent.local),'_actual_case':helper,
        '_verify_checkpoint_scalars':actual.canonical.verify,'_retain_token_tensors':diagnostic.retain})
    fast=SimpleNamespace(**{**vars(actual.cached.parent.fast),
        'GlobalLayer':partial(actual.production.GlobalLayer,GPU_MLP=False)})
    selected=FunctionType(actual.cached.run.__code__,{**actual.cached.run.__globals__,'local':local,
        'fast':fast,'compile':compile_actual,'__doc__':__doc__},'run')
    try:
        selected(plan,output,'global')
        report=base.read(output/'result.json')
        assert report['native_training_bridge']['passed'],'Original native correspondence still required'
    finally:
        path=output/'result.json'
        if path.exists():
            report=base.read(path);report.update(schema='large_sft_actual_global59_probe_v1',
                actual_native_case=plan['actual_native_case'],diagnostic_only=True,admitted=False,
                control_scope='FourKV on GPU2 versus retained heterogeneous native-training VJP; byte mismatch alone is not proof of an arithmetic error.')
            base.write(path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
