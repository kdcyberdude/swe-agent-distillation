"""Native six-decoder control between actual pipeline roots21 and27.

Materialize one decoder graph at a time. Compare the final native forward
boundary, all22 actual Doc2 LoRA gradients and the native input derivative
against the rejected pipeline. No optimizer, gate waiver or MFU admission.
"""
import argparse
import builtins
import gc
import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_pipeline_operand_local_probe as local
except ImportError:
    import large_sft_pipeline_operand_local_probe as local

actual=local.actual
base=actual.base
INDICES=tuple(range(21,27))


def verify_case(plan):
    reference=plan['actual_native_case'];assert base.sha(reference['path'])==reference['sha256']
    data=actual.case(plan)
    assert data['schema']=='large_sft_actual_pipeline_chain21_27_case_v1'
    assert data['layers']==list(INDICES) and plan['physical_gpu']==3
    assert data['checkpoint_identity']==plan['checkpoint_identity']
    assert data['document']==2 and data['total_tokens']==32212
    for record in [*data['tensors'].values(),data['output_boundary'],data['pipeline_capture_readout'],data['pipeline_operand_local_readout']]:
        assert base.sha(record['path'])==record['sha256']
    readout=base.read(data['pipeline_operand_local_readout']['path'])
    assert readout['all_native_full_decoder_gX_and_LoRA_correspondences_exact']
    assert readout['all_token_replays_exact_own_native_control']
    for row in data['parameters']:assert row['layer'] in INDICES and base.sha(row['path'])==row['sha256']
    assert len(data['parameters'])==22


def chain(namespace):
    from safetensors.torch import load_file,save_file
    torch,policy,native,owner,plan,output=[namespace[k] for k in ('torch','policy','native','owner','plan','output')]
    report,publish=namespace['report'],namespace['publish'];data=actual.case(plan)
    assert actual.adapter_digest(torch,policy,plan)==data['initial_adapter_sha256']
    roots={21:namespace['root'].detach().cpu().contiguous()};incoming=namespace['incoming']
    positions={False:namespace['positions'],True:policy.text_model.rotary_emb(namespace['root'],
        torch.arange(32212,device='cuda')[None,:],'full_attention')}
    report.update(schema='large_sft_actual_pipeline_native_chain21_27_v1',layers=list(INDICES),
        forward_checks=[],backward_checks=[],complete=False,admitted=False,diagnostic_only=True)
    def execution(index):
        factory=actual.production.GlobalLayer if index%6==5 else actual.production.LocalLayer
        return factory(torch,policy,index,native,32212,positions[index%6==5],GPU_MLP=False)
    with namespace['norms'].binding(policy,torch,namespace['native_norm'],enabled=True):
        for index in INDICES:
            layer=execution(index)
            with namespace['weights'].binding(owner,[index],4*2**30,enabled=True) as cache,layer.binding():
                with torch.no_grad():value=layer.call(roots[index].cuda(),0)
                roots[index+1]=value.cpu().contiguous();del value
            assert cache.closed
            del layer,cache;gc.collect()
        expected=load_file(data['output_boundary']['path'])['root']
        boundary=actual.metrics(torch,roots[27],expected);del expected
        report['native_forward_final_boundary']=boundary;publish()
        assert boundary['all_bytes'],'Native six-layer forward differs from actual pipeline root27'
        for index in reversed(INDICES):
            layer=execution(index);selected=[(name,p) for name,p in policy.text_model.layers[index].named_parameters() if p.requires_grad]
            parameters=[p for _,p in selected]
            with namespace['weights'].binding(owner,[index],4*2**30,enabled=True) as cache,layer.binding():
                x=roots[index].cuda().requires_grad_();value=layer.call(x,0)
                bits=torch.equal(value.detach().cpu().view(torch.int16),roots[index+1].view(torch.int16))
                report['forward_checks'].append(dict(layer=index,all_native_recomputed_output_bytes=bits));publish()
                assert bits,'Native forward recomputation differs'
                gx,*gp=torch.autograd.grad(value,(x,*parameters),incoming)
                checks=[]
                for (name,_),gradient in zip(selected,gp):
                    full=f'text_model.layers.{index}.'+name;row=next(z for z in data['parameters'] if z['name']==full)
                    expected=load_file(row['path'])['document2_gradient_before_route_AVG']
                    checks.append(dict(name=name,**actual.metrics(torch,gradient,expected)))
                path=output/f'native_chain_layer{index}.safetensors'
                save_file(dict(input_gradient=gx.detach().cpu().contiguous(),
                    **{'gradient_'+name:g.detach().cpu().contiguous() for (name,_),g in zip(selected,gp)}),str(path))
                report['backward_checks'].append(dict(layer=index,LoRA=checks,input_gradient_norm=float(gx.float().norm()),
                    reference=dict(path=str(path),sha256=base.sha(path))))
                publish();assert all(z['all_bytes'] for z in checks),'Native chain LoRA differs from actual pipeline'
                incoming=gx.detach();del gx,gp,x,value,expected
            assert cache.closed
            del layer,cache;gc.collect()
        expected=actual.load_tensor(plan,'input_gradient')
        report['native_chain_input_gradient']=actual.metrics(torch,incoming,expected);publish()
        assert report['native_chain_input_gradient']['all_bytes'],'Native six-layer input derivative differs from actual pipeline'
    owner.close();assert not owner.active and owner.raw_bytes==0 and not owner.raw_items
    report.update(complete=True,passed=True,owned_methods_restored=True,streams_joined=True,raw_owner_closed=True)
    torch.cuda.synchronize();publish()


def compile_chain(source,filename,mode):
    def final(source,filename,mode):
        source=actual.canonical.parent.layers.stage.fast.local.attention.replace(source,[
            ('assert card in (2,5)','assert card==3',1),
            ("    execution=layer.Layer(torch,policy,plan['layer_index'],native,total,positions)",
             '    _native_chain(locals())\n    return',1),
        ])
        return builtins.compile(source,filename,mode)
    compiler=FunctionType(actual.compile_actual.__code__,{**vars(actual),
        'builtins':SimpleNamespace(compile=final)},'compile_actual')
    return compiler(source,filename,mode)


def run(plan,output):
    import os
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    verify_case(plan);actual.diagnostics.verify_checkpoint(plan['checkpoint_identity'])
    helper=SimpleNamespace(load_tensor=actual.load_tensor,adapter_digest=actual.adapter_digest,bridge=actual.bridge)
    namespace={**vars(actual.cached.parent.local),'_actual_case':helper,
        '_verify_checkpoint_scalars':actual.canonical.verify,'_native_chain':chain,'__doc__':__doc__}
    exec(compile_chain(inspect.getsource(actual.cached.parent.local.run),__file__+':native_chain','exec'),namespace)
    namespace['run'](plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
