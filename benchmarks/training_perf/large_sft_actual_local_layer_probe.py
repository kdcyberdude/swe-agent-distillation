"""Native Doc2 layer21/27 inputs and incoming derivatives, with original B0.

First require the standalone full decoder to reproduce the actual native
training VJP and four LoRA gradients. Only then run the existing exact token
replay checks. A failed bridge is diagnostic evidence, never admission.
"""
import argparse
import builtins
import hashlib
from functools import partial
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_checkpoint_scalars as canonical
    from . import large_sft_cached_probe_v2 as cached
    from . import large_sft_token_pipeline_layers as production
    from . import large_sft_token_pipeline_diagnostics as diagnostics
except ImportError:
    import large_sft_checkpoint_scalars as canonical
    import large_sft_cached_probe_v2 as cached
    import large_sft_token_pipeline_layers as production
    import large_sft_token_pipeline_diagnostics as diagnostics

base=cached.parent.local.base


def case(plan):return base.read(plan['actual_native_case']['path'])


def verify_case(plan):
    record=plan['actual_native_case'];assert base.sha(record['path'])==record['sha256']
    data=case(plan)
    assert data['layer']==plan['layer_index'] and data['layer'] in (21,27)
    assert data['document']==2 and data['total_tokens']==32212 and plan['physical_gpu']==2
    assert data['checkpoint_identity']==plan['checkpoint_identity']
    assert data['initial_adapter_sha256']=='048a222b1920eb22a0d468baff7555a61acd1a46b67aba97bf82df6ef4dad5f8'
    for reference in [*data['tensors'].values(),data['native_parameter_gradients'],data['native_chain_acceptance']]:
        assert base.sha(reference['path'])==reference['sha256']
    acceptance=base.read(data['native_chain_acceptance']['path'])
    assert acceptance['passed'] and acceptance['native_state_and_norm_loss_parity']
    assert 'native_control_result' not in plan


def load_tensor(plan,kind):
    from safetensors.torch import load_file
    return load_file(case(plan)['tensors'][kind]['path'])[kind]


def adapter_digest(torch,policy,plan):
    parameters=[p for p in policy.parameters() if p.requires_grad];assert len(parameters)==220
    digest=hashlib.sha256()
    for p in parameters:digest.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    actual=digest.hexdigest();assert actual==case(plan)['initial_adapter_sha256']
    return actual


def metrics(torch,actual,expected):
    actual=actual.detach().cpu().contiguous();expected=expected.contiguous()
    assert actual.shape==expected.shape and actual.dtype==expected.dtype==torch.bfloat16
    difference=denominator=left=dot=0.
    for a,b in zip(actual.reshape(-1).split(2**20),expected.reshape(-1).split(2**20)):
        a,b=a.double(),b.double()
        difference+=(a-b).square().sum().item();denominator+=b.square().sum().item()
        left+=a.square().sum().item();dot+=(a*b).sum().item()
    return dict(all_bytes=torch.equal(actual.view(torch.int16),expected.view(torch.int16)),
        relative_L2=(difference/denominator)**.5 if denominator else (0. if not left else None),
        actual_norm=left**.5,expected_norm=denominator**.5,
        cosine=dot/(left*denominator)**.5 if left and denominator else None)


def bridge(torch,plan,gx,selected,gradients):
    from safetensors import safe_open
    data=case(plan);input_gradient=metrics(torch,gx,load_tensor(plan,'input_gradient'));rows=[]
    with safe_open(data['native_parameter_gradients']['path'],framework='pt',device='cpu') as reader:
        for (name,_),gradient in zip(selected,gradients):
            full=f'text_model.layers.{data["layer"]}.'+name
            key=next(row['key'] for row in data['parameters'] if row['name']==full)
            rows.append(dict(name=name,**metrics(torch,gradient,reader.get_tensor(key))))
    assert len(rows)==4
    return dict(actual_native_input_gradient=input_gradient,actual_native_parameter_gradients=rows,
        passed=input_gradient['all_bytes'] and all(row['all_bytes'] for row in rows),
        scope='Same actual native root/incoming/B0; exact original native training VJP/LoRA bridge required before token replay.')


def actual_source(source):
    return canonical.parent.layers.stage.fast.local.attention.replace(source,[
        ("value=torch.full(target.shape,.001,dtype=torch.float32)","value=torch.zeros(target.shape,dtype=torch.float32)",1),
        ("root=reader.get_tensor('model.language_model.embed_tokens.weight').index_select(0,ids).cuda().unsqueeze(0)",
         "root=_actual_case.load_tensor(plan,'root').cuda()",1),
        ('    root=root*policy.text_model.embed_tokens.embed_scale\n',
         '    # Actual native decoder root already contains upstream transforms.\n',1),
        ('policy.text_model.layers[0].named_parameters()',"policy.text_model.layers[plan['layer_index']].named_parameters()",1),
        ("incoming=(torch.randn(root.shape,generator=torch.Generator(device='cpu').manual_seed(731),dtype=torch.bfloat16)*.001).cuda()",
         "incoming=_actual_case.load_tensor(plan,'incoming').cuda()",1),
        ('LoRA_B_operation_override=.001','LoRA_B_operation_override=0.',1),
        ('    def publish():\n',"    report['initial_adapter_sha256']=_actual_case.adapter_digest(torch,policy,plan)\n    def publish():\n",1),
        ('layer.Layer(torch,policy,0,native,total,positions)',"layer.Layer(torch,policy,plan['layer_index'],native,total,positions)",1),
        ('weights.binding(owner,[0],4*2**30',"weights.binding(owner,[plan['layer_index']],4*2**30",1),
        ('        publish();del x,expected_y,expected_gx,expected_gp',
         "        report['native_training_bridge']=_actual_case.bridge(torch,plan,expected_gx,selected,expected_gp)\n"
         "        publish();assert report['native_training_bridge']['passed'],'Standalone decoder differs from actual native training VJP'\n"
         '        del x,expected_y,expected_gx,expected_gp',1),
    ])


def compile_actual(source,filename,mode):
    def compile_final(source,filename,mode):return builtins.compile(actual_source(source),filename,mode)
    selected=FunctionType(canonical.probe_compile.__code__,{**vars(canonical),
        'builtins':SimpleNamespace(compile=compile_final)},'probe_compile')
    return selected(source,filename,mode)


def run(plan,output):
    verify_case(plan);diagnostics.verify_checkpoint(plan['checkpoint_identity'])
    helper=SimpleNamespace(load_tensor=load_tensor,adapter_digest=adapter_digest,bridge=bridge)
    local=SimpleNamespace(**{**vars(cached.parent.local),'_actual_case':helper,'_verify_checkpoint_scalars':canonical.verify})
    fast=SimpleNamespace(**{**vars(cached.parent.fast),'LocalLayer':partial(production.LocalLayer,GPU_MLP=False)})
    selected=FunctionType(cached.run.__code__,{**cached.run.__globals__,'local':local,'fast':fast,
        'compile':compile_actual,'__doc__':__doc__},'run')
    selected(plan,output,'local')
    report=base.read(output/'result.json')
    assert report['native_training_bridge']['passed'] and report['execution']['value_cache']['GPU_MLP_capacity_bytes']==0
    report.update(schema='large_sft_actual_native_local_decoder_bytes_v1',layer_index=plan['layer_index'],
        actual_native_case=plan['actual_native_case'],production_GPU_MLP_cache=False)
    base.write(output/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
