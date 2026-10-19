"""Default-off full-document native-QAT token pipeline short pilot.

One document at a time, six fixed heterogeneous stages, exact cached decoder
replay, separate document BF16 gradients, original NCCL AVG/clip/AdamW.
Use the existing bounded controller and inherited six-GPU lease witness.
Operation admission is mandatory; this worker has no performance admission.
"""
import argparse
from contextlib import ExitStack
from datetime import timedelta
import hashlib
import math
import os
from pathlib import Path
import signal
import sys
import time
from types import FunctionType

try:
    from . import large_sft_run as base
    from . import large_sft_token_pipeline_layers as layers
    from . import large_sft_token_pipeline_schedule as schedule
    from . import large_sft_token_gradient_route as routing
    from . import large_sft_stage_prepared as prepared
    from . import large_sft_rmsnorm as fused_norm
except ImportError:
    import large_sft_run as base
    import large_sft_token_pipeline_layers as layers
    import large_sft_token_pipeline_schedule as schedule
    import large_sft_token_gradient_route as routing
    import large_sft_stage_prepared as prepared
    import large_sft_rmsnorm as fused_norm


def validate_plan(plan):
    base.validate_plan(plan)
    assert plan['mode']=='pilot' and plan['updates']==2 and plan['norm_native_reductions'] is False
    assert plan['token_stages']==[list(row) for row in schedule.STAGES]
    assert plan['token_GPU_MLP']==list(schedule.GPU_MLP)
    reference=plan['token_pipeline_operation_admission']
    assert base.sha(reference['path'])==reference['sha256']
    admission=base.read(reference['path'])
    assert admission['admitted'] and admission['all_required_operation_jobs_closed']
    for name,digest in admission['source_sha256'].items():assert plan['source_sha256'][name]==digest
    assert len(plan['reference_gradient_norms'])==3
    assert plan['first_gradient_reference']==2.2446584701538086
    assert plan['cost']['host_max_ram_gib']==208
    return plan


def materialize(torch,policy,native,old,rank,stage_index):
    from safetensors import safe_open
    generator=torch.Generator(device='cpu').manual_seed(7)
    with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
        for name,target in list(policy.state_dict().items()):
            if name in ('text_model.embed_tokens.weight','lm_head.weight'):continue
            source=old.resum.checkpoint_key(name)
            if source is None and name.endswith('lora_A.weight'):
                value=torch.empty(target.shape,dtype=torch.float32)
                torch.nn.init.kaiming_uniform_(value,a=math.sqrt(5),generator=generator)
            elif source is None and name.endswith('lora_B.weight'):value=torch.zeros(target.shape,dtype=torch.float32)
            elif name.endswith('layer_scalar'):value=torch.ones(target.shape,dtype=torch.bfloat16)
            else:
                assert source in reader.keys(),(name,source)
                value=reader.get_tensor(source)
            assert tuple(value.shape)==tuple(target.shape)
            module_name,field=name.rsplit('.',1);module=policy.get_submodule(module_name)
            value=value.to(device=rank,dtype=torch.bfloat16)
            if field in module._parameters:
                setattr(module,field,torch.nn.Parameter(value,requires_grad=module._parameters[field].requires_grad))
            else:module.register_buffer(field,value)
        if stage_index in (0,5):
            embedding=reader.get_tensor('model.language_model.embed_tokens.weight').to(device=rank,dtype=torch.bfloat16)
            parameter=torch.nn.Parameter(embedding,requires_grad=False)
            policy.text_model.embed_tokens.weight=policy.lm_head.weight=parameter
    old.resum.materialize_nonpersistent_buffers(policy,torch.device('cuda',rank))


def rank_main(plan,output):
    rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==6
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Token pipeline worker bound')))
    signal.alarm(plan['cost']['worker_seconds'])
    base.write(output/f'rank{rank}.boot.json',dict(pid=os.getpid(),rank=rank))
    witness=base.check_rank_lease(output,plan)
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    import torch
    import torch.distributed as dist
    import qat_bf16_recomputed_policy_v25 as factory
    import qat_actor_native_marlin_linear_v4 as native
    import qat_actor_eager_native_norm_forward_v2 as original_norm
    import qat_full_update as old
    from training_state import export_training_state
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    props=torch.cuda.get_device_properties(rank)
    assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][rank].lower().removeprefix('gpu-')
    cap=(28 if rank in (0,1,5) else 23)*2**30
    torch.cuda.set_per_process_memory_fraction(cap/props.total_memory,rank)
    dist.init_process_group('nccl',timeout=timedelta(seconds=120))
    rows=[];owner=None
    report=dict(rank=rank,rows=rows,complete=False,cleanup_complete=False,MFU_qualified=False,
        numerical_qualified=False,training_quality_qualified=False,scope=__doc__,lease_witness=witness)
    def publish():
        report.update(peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),allocator_cap_bytes=cap)
        base.write(output/f'rank{rank}.result.json',report)
    try:
        stage_index=next(i for i,row in enumerate(schedule.STAGES) if row[0]==rank)
        _,begin,end=schedule.STAGES[stage_index];indices=list(range(begin,end))
        native.disable_native_marlin_cpu_mirror();policy=factory.make_policy(native.BASE)
        assert policy.text_model.config.num_kv_shared_layers==0
        owned=base.load(base.RESEARCH/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','pipeline_raw_owner')
        decode=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','pipeline_native_decode')
        owner=owned.RawOwner(torch,native,decode.decode_weight,owned.checkpoint_raw_loader,
            torch.device('cuda',rank),4*2**30,root_admitted=True)
        owned.install_into_meta_policy(policy,owner)
        materialize(torch,policy,native,old,rank,stage_index)
        original=base.load(base.RESEARCH/'grpo-fullcycle-large-default-20261011-fullmodel-v1.py','pipeline_native_optimizer_contract')
        selected=original.trainable_rows(policy,torch)
        parameters=[p for _,p,_ in selected];names=[name for name,_,_ in selected]
        local_rows=[(name,p,layer) for name,p,layer in selected if layer in indices]
        owners=[next(gpu for gpu,start,stop in schedule.STAGES if start<=layer<stop) for layer in range(60)]
        description=routing.layout(selected,owners)
        send=torch.empty((6,description['elements_by_owner'][rank]),device=rank,dtype=torch.bfloat16)
        slots=[routing.document_slots(send,description,rank,document) for document in range(6)]
        fixture=base.read(plan['inputs']);examples=fixture['examples'];lengths=[len(x['input_ids']) for x in examples]
        assert lengths==plan['operation']['actual_tokens'] and fixture['global_target_tokens']==2027
        assert sum(len(x['input_ids'])-x['loss_start'] for x in examples)==2027
        initial=[p.detach().clone() for p in parameters]
        def digest():
            state=hashlib.sha256()
            for p in parameters:state.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            return state.hexdigest()
        initial_digest=digest();report['initial_adapter_sha256']=initial_digest
        optimizer=torch.optim.AdamW(parameters,lr=1e-5)
        def positions(total):
            proxy=torch.empty((1,1,5376),device=rank,dtype=torch.bfloat16)
            ids=torch.arange(total,device=rank)[None,:]
            return {global_attention:policy.text_model.rotary_emb(proxy,ids,
                'full_attention' if global_attention else 'sliding_attention') for global_attention in (False,True)}
        execution=layers.Stage(torch,policy,indices,native,lengths[0],positions(lengths[0]),
            GPU_MLP=[index for index in schedule.GPU_MLP if index in indices])
        unused=base.load(base.RESEARCH/'baseline32k-large-unused-kv-v1.py','pipeline_unused_KV')
        with ExitStack() as contexts:
            contexts.enter_context(unused.binding(policy,enabled=True))
            contexts.enter_context(fused_norm.binding(policy,torch,original_norm,enabled=True))
            weight_cache=contexts.enter_context(prepared.binding(owner,indices,4*2**30,enabled=True))
            contexts.enter_context(execution.binding())
            for repetition in range(3):
                if repetition==1:
                    with torch.no_grad():
                        for p,value in zip(parameters,initial):p.copy_(value)
                    optimizer=torch.optim.AdamW(parameters,lr=1e-5)
                    assert digest()==initial_digest
                    control=output/'pm_sync';token=base.read(control/'config.json')['token']
                    base.write(control/f'rank{rank}.ready.json',dict(token=token,rank=rank,pid=os.getpid()))
                    deadline=time.monotonic()+60
                    while not (control/'release.json').exists():
                        assert time.monotonic()<deadline,'Collector release bound'
                        time.sleep(.05)
                    assert base.read(control/'release.json')==dict(token=token,status='ready')
                optimizer.zero_grad(set_to_none=True);policy.zero_grad(set_to_none=True)
                dist.barrier();torch.cuda.synchronize();began=time.monotonic()
                losses=[];documents=[];hidden=incoming=final_states=final_gradient=None
                for event in schedule.tasks(stage_index,lengths):
                    document=event['document'];kind=event['kind'];total=lengths[document]
                    start,end=event.get('start'),event.get('end')
                    if kind=='begin':
                        if document or repetition:execution.reset(total,positions(total))
                        ids=torch.tensor(examples[document]['input_ids'],device=rank,dtype=torch.int64)
                        first_gradient=True
                        if stage_index==5:final_states=torch.empty((1,total,5376),device=rank,dtype=torch.bfloat16)
                    elif kind=='root':
                        with torch.no_grad():hidden=policy.text_model.embed_tokens(ids[start:end][None,:])
                    elif kind=='recvF':
                        hidden=torch.empty((1,end-start,5376),device=rank,dtype=torch.bfloat16)
                        dist.recv(hidden,src=schedule.STAGES[stage_index-1][0])
                    elif kind=='forward':
                        with torch.no_grad():hidden=execution.forward(hidden,start)
                        if stage_index==5:final_states[:,start:end].copy_(hidden);hidden=None
                    elif kind=='sendF':dist.send(hidden,dst=schedule.STAGES[stage_index+1][0]);hidden=None
                    elif kind=='head':
                        with torch.enable_grad():
                            states=final_states.detach().requires_grad_()
                            normalized=policy.text_model.norm(states)[0]
                            target_positions=torch.arange(examples[document]['loss_start'],total,device=rank)
                            logprobs=old.resum.selected_logprobs(normalized,policy.lm_head,ids,target_positions,
                                chunk_size=128,softcap=policy.text_model.config.final_logit_softcapping)
                            loss=-logprobs.sum()*6/2027
                            final_gradient,=torch.autograd.grad(loss,states)
                        assert bool(torch.isfinite(loss));losses.append(float(loss.detach())/6)
                        del states,normalized,logprobs,loss
                    elif kind=='begin_backward':execution.begin_backward()
                    elif kind=='head_gradient':incoming=final_gradient[:,start:end]
                    elif kind=='recvB':
                        incoming=torch.empty((1,end-start,5376),device=rank,dtype=torch.bfloat16)
                        dist.recv(incoming,src=schedule.STAGES[stage_index+1][0])
                    elif kind=='backward':
                        incoming,*gradients=execution.backward(start,incoming,[p for _,p,_ in local_rows])
                        for (name,p,_),gradient in zip(local_rows,gradients):
                            assert gradient.shape==p.shape and gradient.dtype==torch.bfloat16
                            slots[document][name].copy_(gradient) if first_gradient else slots[document][name].add_(gradient)
                        first_gradient=False;del gradients
                    elif kind=='sendB':dist.send(incoming,dst=schedule.STAGES[stage_index-1][0]);incoming=None
                    elif kind=='finish':
                        documents.append(dict(document=document,execution=execution.finish()))
                        final_states=final_gradient=hidden=incoming=None
                    else:raise AssertionError(kind)
                received=routing.route(torch,dist,send,description);routing.assign(selected,received,description)
                sync=original.mean_allreduce(torch,dist,policy,enabled=True)
                norm_squared=torch.zeros((),device=rank,dtype=torch.float32)
                for p in parameters:
                    assert p.grad is not None and bool(torch.isfinite(p.grad).all())
                    if rank==0:norm_squared.add_(p.grad.float().square().sum())
                norm_tensor=norm_squared.sqrt();dist.broadcast(norm_tensor,src=0);norm=float(norm_tensor)
                assert math.isfinite(norm) and norm>0
                reference=plan['reference_gradient_norms'][repetition]
                assert abs(norm-reference)/reference<=.05,'Unchanged prospective gradient trajectory gate'
                assert repetition or abs(norm-plan['first_gradient_reference'])/plan['first_gradient_reference']<=.05
                with torch.no_grad():
                    for p in parameters:p.grad.mul_(min(1.,1./norm))
                optimizer.step();dist.barrier();torch.cuda.synchronize();stopped=time.monotonic()
                assert all(int(optimizer.state[p]['step'])==max(1,repetition) for p in parameters)
                rows.append(dict(repetition=repetition,warmup=repetition==0,start_monotonic_seconds=began,
                    stop_monotonic_seconds=stopped,step_seconds=stopped-began,adapter_grad_norm=norm,
                    reference_grad_norm=reference,original_gradient_reduction=sync,documents=documents,
                    global_loss_contributions=losses,all6_full_documents=True,global_target_tokens=2027))
                report['optimizer_steps']=max(1,repetition);publish()
                del received
            report['prepared_weights']=weight_cache.report()
        owner.close();owner=None
        export_training_state(parameters,names,optimizer,output,rank,gather_adapters=False)
        report.update(complete=True,cleanup_complete=True,optimizer_steps=2)
        publish()
        assert report['peak_GPU_allocated_bytes']<=cap and report['peak_GPU_reserved_bytes']<=cap
    except BaseException as error:
        report['error']=f'{type(error).__name__}: {error}';publish();raise
    finally:
        dist.destroy_process_group();signal.alarm(0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true');args=parser.parse_args()
    if args.rank:rank_main(validate_plan(base.read(args.plan)),args.output)
    else:
        controller=FunctionType(base.controller.__code__,{**vars(base),'validate_plan':validate_plan,
            'ENTRY':Path(__file__).resolve()},'controller')
        controller(args.plan.resolve(),args.output)


if __name__=='__main__':main()
