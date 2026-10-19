"""Full native decoder versus cached token replay; all output/gradient bytes.

Reuse retained natural32212 decoder operation controls and represented inputs.
Skip attention and O/gate/up/down forward recomputation during backward while
keeping the original VJPs. This is neither a full pipeline nor an MFU result.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_fast_token_layer as fast
    from . import large_sft_local_token_layer_probe as local
    from . import large_sft_global_token_layer_probe as global_probe
except ImportError:
    import large_sft_fast_token_layer as fast
    import large_sft_local_token_layer_probe as local
    import large_sft_global_token_layer_probe as global_probe


def run(plan,output,kind):
    import inspect
    from safetensors.torch import load_file
    global_attention=kind=='global'
    source=global_probe.source() if global_attention else inspect.getsource(local.run)
    if 'native_control_result' in plan:
        control=local.base.read(plan['native_control_result'])
        assert control['passed'] and control['complete'] and control['total_tokens']==32212
        assert control['norm_native_reductions'] is False and control['LoRA_B_operation_override']==.001
        for path,digest in control['source_sha256'].items():assert plan['source_sha256'][path]==digest,path
        for key in ('inputs','reference'):
            assert local.base.sha(control[key]['path'])==control[key]['sha256']
        before="""        x=root.detach().requires_grad_();expected_y=execution.call(x,0)
        expected_gx,*expected_gp=torch.autograd.grad(expected_y,(x,*parameters),incoming)
        reference=dict(output=expected_y.detach().cpu(),input_gradient=expected_gx.cpu(),
            **{'gradient_'+name:value.cpu() for (name,_),value in zip(selected,expected_gp)})
        reference_path=output/'native_layer_reference.safetensors';save_file(reference,str(reference_path))"""
        after="""        assert report['inputs']['sha256']==_native_control['inputs']['sha256']
        reference_path=Path(_native_control['reference']['path'])
        reference=_load_reference(str(reference_path))
        report['reused_native_control']=_native_control_path"""
        source=fast.local.attention.replace(source,[(before,after,1),
            ('publish();del x,expected_y,expected_gx,expected_gp','publish()',1)])
    namespace={**vars(local),'__doc__':__doc__,
        'layer':SimpleNamespace(Layer=fast.GlobalLayer if global_attention else fast.LocalLayer),
        '_native_control':control if 'native_control_result' in plan else None,
        '_native_control_path':plan.get('native_control_result'),'_load_reference':load_file}
    exec(compile(source,__file__+':native_decoder_probe','exec'),namespace)
    namespace['run'](plan,output)
    report=local.base.read(output/'result.json')
    report.update(schema='large_sft_fast_token_layer_bytes_v1',attention_kind=kind,
        cached_attention_placeholder=True,native_forward_projection_replay=False)
    local.base.write(output/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--kind',choices=('local','global'),required=True)
    args=parser.parse_args();run(local.base.read(args.plan),args.output,args.kind)
