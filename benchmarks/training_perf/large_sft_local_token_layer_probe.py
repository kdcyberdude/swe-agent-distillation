"""Natural32212 native first decoder layer versus full causal token replay.

Use factory25, current fused-norm VJP, native Marlin/LoRA/RoPE, current local
attention, and original OwnerFixedBase. Actual document2 embedding rows are
the input; represented dense incoming gradients are retained. Nonzero LoRA B
exercises A and B gradients in this operation test, not a training update.
Require every output, input-gradient and LoRA-gradient byte before admission.
No complete-model, pipeline-speed, MFU or training-quality claim.
"""
import argparse
import math
import os
from pathlib import Path
import signal
import sys
import time

try:
    from . import large_sft_run as base
    from . import large_sft_stage_prepared as weights
    from . import large_sft_local_token_layer as layer
    from . import large_sft_rmsnorm as norms
except ImportError:
    import large_sft_run as base
    import large_sft_stage_prepared as weights
    import large_sft_local_token_layer as layer
    import large_sft_rmsnorm as norms


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    card=plan['physical_gpu'];assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300second native token layer screen')))
    signal.alarm(300);began=time.monotonic()
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    import qat_bf16_recomputed_policy_v25 as factory
    import qat_actor_native_marlin_linear_v4 as native
    import qat_actor_eager_native_norm_forward_v2 as native_norm
    import qat_full_update as old
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
    cap=(28 if card==5 else 23)*2**30;torch.cuda.set_per_process_memory_fraction(cap/props.total_memory)
    native.disable_native_marlin_cpu_mirror();policy=factory.make_policy(native.BASE)
    owned=base.load(base.RESEARCH/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','layer_original_owner')
    decode=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','layer_original_decode')
    owner=owned.RawOwner(torch,native,decode.decode_weight,owned.checkpoint_raw_loader,
        torch.device('cuda',0),4*2**30,root_admitted=True)
    registration=owned.install_into_meta_policy(policy,owner)
    generator=torch.Generator(device='cpu').manual_seed(7)
    fixture=base.read(plan['inputs']);example=fixture['examples'][2]
    ids=torch.tensor(example['input_ids'],dtype=torch.int64);total=ids.numel();assert total==32212
    with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
        for name,target in list(policy.state_dict().items()):
            if name in ('text_model.embed_tokens.weight','lm_head.weight'):continue
            source=old.resum.checkpoint_key(name)
            if source is None and name.endswith('lora_A.weight'):
                value=torch.empty(target.shape,dtype=torch.float32)
                torch.nn.init.kaiming_uniform_(value,a=math.sqrt(5),generator=generator)
            elif source is None and name.endswith('lora_B.weight'):value=torch.full(target.shape,.001,dtype=torch.float32)
            elif name.endswith('layer_scalar'):value=torch.ones(target.shape,dtype=torch.bfloat16)
            else:
                assert source in reader.keys(),(name,source)
                value=reader.get_tensor(source)
            assert tuple(value.shape)==tuple(target.shape)
            parent,field=name.rsplit('.',1);module=policy.get_submodule(parent)
            value=value.to(device='cuda',dtype=torch.bfloat16)
            if field in module._parameters:
                setattr(module,field,torch.nn.Parameter(value,requires_grad=module._parameters[field].requires_grad))
            else:module.register_buffer(field,value)
        root=reader.get_tensor('model.language_model.embed_tokens.weight').index_select(0,ids).cuda().unsqueeze(0)
    old.resum.materialize_nonpersistent_buffers(policy,torch.device('cuda',0))
    root=root*policy.text_model.embed_tokens.embed_scale
    selected=[(name,p) for name,p in policy.text_model.layers[0].named_parameters() if p.requires_grad]
    assert len(selected)==4
    parameters=[p for _,p in selected]
    positions=policy.text_model.rotary_emb(root,torch.arange(total,device='cuda')[None,:],'sliding_attention')
    incoming=(torch.randn(root.shape,generator=torch.Generator(device='cpu').manual_seed(731),dtype=torch.bfloat16)*.001).cuda()
    output.mkdir(parents=True,exist_ok=False)
    input_path=output/'represented_inputs.safetensors'
    save_file(dict(root=root.cpu().contiguous(),incoming=incoming.cpu().contiguous(),
        **{name:p.detach().cpu().contiguous() for name,p in selected}),str(input_path))
    report=dict(schema='large_sft_local_token_layer_bytes_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],total_tokens=total,
        scope=__doc__,complete=False,MFU_qualified=False,training_quality_qualified=False,
        inputs=dict(path=str(input_path),sha256=base.sha(input_path)),LoRA_B_operation_override=.001,
        factory='qat_bf16_recomputed_policy_v25',norm_native_reductions=False,checks=[])
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),allocator_cap_bytes=cap)
        base.write(output/'result.json',report)
    execution=layer.Layer(torch,policy,0,native,total,positions)
    with norms.binding(policy,torch,native_norm,enabled=True),weights.binding(owner,[0],4*2**30,enabled=True),execution.binding():
        x=root.detach().requires_grad_();expected_y=execution.call(x,0)
        expected_gx,*expected_gp=torch.autograd.grad(expected_y,(x,*parameters),incoming)
        reference=dict(output=expected_y.detach().cpu(),input_gradient=expected_gx.cpu(),
            **{'gradient_'+name:value.cpu() for (name,_),value in zip(selected,expected_gp)})
        reference_path=output/'native_layer_reference.safetensors';save_file(reference,str(reference_path))
        report['reference']=dict(path=str(reference_path),sha256=base.sha(reference_path))
        publish();del x,expected_y,expected_gx,expected_gp
        with torch.no_grad():
            for start in range(0,total,1024):
                end=min(total,start+1024)
                actual=execution.forward(root[:,start:end],start)
                expected=reference['output'][:,start:end].cuda()
                bits=torch.equal(actual.view(torch.int16),expected.view(torch.int16))
                report['checks'].append(dict(phase='forward',start=start,end=end,all_output_bytes=bits))
                publish();assert bits,'Full versus token layer output bytes differ'
                del actual,expected
        execution.begin_backward()
        accumulated=[torch.zeros_like(p) for p in parameters]
        for start in reversed(range(0,total,1024)):
            end=min(total,start+1024)
            gx,*gp=execution.backward(start,incoming[:,start:end],parameters)
            expected=reference['input_gradient'][:,start:end].cuda()
            bits=torch.equal(gx.view(torch.int16),expected.view(torch.int16))
            report['checks'].append(dict(phase='backward',start=start,end=end,all_input_gradient_bytes=bits))
            publish();assert bits,'Full versus token layer input-gradient bytes differ'
            for accumulator,gradient in zip(accumulated,gp):accumulator.add_(gradient)
            del gx,gp,expected
        parameter_checks=[]
        for (name,_),actual in zip(selected,accumulated):
            expected=reference['gradient_'+name].cuda()
            parameter_checks.append(dict(name=name,all_gradient_bytes=torch.equal(actual.view(torch.int16),expected.view(torch.int16))))
        report['LoRA_parameter_checks']=parameter_checks;publish()
        assert all(row['all_gradient_bytes'] for row in parameter_checks),'Full versus token layer LoRA-gradient accumulation bytes differ'
        report['execution']=execution.finish()
    assert torch.cuda.max_memory_allocated()<=cap and torch.cuda.max_memory_reserved()<=cap
    owner.close()
    report.update(complete=True,passed=True,owned_methods_restored=True,streams_joined=True)
    publish();signal.alarm(0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
