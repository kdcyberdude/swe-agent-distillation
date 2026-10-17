"""Six-GPU transport proof at the original BF16 NCCL AVG boundary.

Use the factory's actual220 LoRA shapes and original mean_allreduce unchanged.
Compare original per-document gradients and original reduced gradients against
unequal stage-owner all-to-all then the same reducer, for contiguous and
noncontiguous layer ownership. No frozen model GEMMs or training update.
"""
import argparse
from datetime import timedelta
import os
from pathlib import Path
import signal
import sys

try:
    from . import large_sft_run as base
    from . import large_sft_token_gradient_route as routing
except ImportError:
    import large_sft_run as base
    import large_sft_token_gradient_route as routing


def owner_layouts():
    contiguous=[next(gpu for gpu,start,end in ((2,0,9),(0,9,20),(3,20,29),(1,29,41),(4,41,48),(5,48,60))
        if start<=layer<end) for layer in range(60)]
    excursion=contiguous.copy();excursion[45]=0
    return dict(contiguous=contiguous,local45_to_GPU0=excursion)


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==6
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('110second gradient NCCL proof')))
    signal.alarm(110)
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    import torch
    import torch.distributed as dist
    from safetensors.torch import save_file
    import qat_bf16_recomputed_policy_v25 as factory
    import qat_actor_native_marlin_linear_v4 as native
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
    props=torch.cuda.get_device_properties(rank)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[rank].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(4*2**30/props.total_memory,rank)
    policy=factory.make_policy(native.BASE)
    for name,p in tuple(policy.named_parameters()):
        if not p.requires_grad:continue
        parent,field=name.rsplit('.',1)
        setattr(policy.get_submodule(parent),field,torch.nn.Parameter(torch.zeros(p.shape,device=rank,dtype=torch.bfloat16)))
    original=base.load(base.RESEARCH/'grpo-fullcycle-large-default-20261011-fullmodel-v1.py','token_route_native_mean')
    rows=original.trainable_rows(policy,torch);assert len(rows)==220
    def gradient(document,index,p):
        # Exact represented BF16 inputs retained below; no random generator or
        # rank-specific CUDA seeds can silently change the native control.
        bits=(torch.arange(p.numel(),device=rank,dtype=torch.int32)*17+document*509+index*37)%1021-510
        return (bits.to(torch.bfloat16)*.00002).reshape(p.shape)
    output.mkdir(parents=True,exist_ok=True)
    report=dict(schema='large_sft_token_gradient_NCCL_bytes_v1',rank=rank,complete=False,
        scope=__doc__,source_sha256=plan['source_sha256'],cases=[],MFU_qualified=False,training_quality_qualified=False)
    def publish():base.write(output/f'rank{rank}.json',report)
    publish()
    dist.init_process_group('nccl',timeout=timedelta(seconds=40))
    try:
        for index,(_,p,_) in enumerate(rows):p.grad=gradient(rank,index,p)
        expected_local=torch.cat([p.grad.reshape(-1) for _,p,_ in rows])
        report['native_control_reduction']=original.mean_allreduce(torch,dist,policy,enabled=True)
        expected_reduced=torch.cat([p.grad.reshape(-1) for _,p,_ in rows])
        for name,owners in owner_layouts().items():
            description=routing.layout(rows,owners)
            send=torch.empty((6,description['elements_by_owner'][rank]),device=rank,dtype=torch.bfloat16)
            for document in range(6):
                slots=routing.document_slots(send,description,rank,document)
                for index,(parameter,p,_) in enumerate(rows):
                    if description['entries'][index]['owner']==rank:slots[parameter].copy_(gradient(document,index,p))
            received=routing.route(torch,dist,send,description);routing.assign(rows,received,description)
            local=torch.cat([p.grad.reshape(-1) for _,p,_ in rows])
            local_bits=torch.equal(local.view(torch.int16),expected_local.view(torch.int16))
            assert local_bits,'Stage routing changed original per-document BF16 bits'
            reduction=original.mean_allreduce(torch,dist,policy,enabled=True)
            reduced=torch.cat([p.grad.reshape(-1) for _,p,_ in rows])
            reduced_bits=torch.equal(reduced.view(torch.int16),expected_reduced.view(torch.int16))
            record=dict(layout=name,owners=owners,elements_by_owner=description['elements_by_owner'],
                all_original_document_gradient_bits=local_bits,all_original_NCCL_AVG_bits=reduced_bits,
                native_reduction=reduction)
            tensors=output/f'rank{rank}.{name}.safetensors'
            save_file(dict(stage_sent=send,owner_order_received=received,
                native_document_gradient=expected_local,native_AVG=expected_reduced,routed_AVG=reduced),str(tensors))
            record['retained']=dict(path=str(tensors),sha256=base.sha(tensors))
            report['cases'].append(record);publish();assert reduced_bits,'Original NCCL AVG boundary bytes differ'
            del send,received,local,reduced
        dist.barrier();torch.cuda.synchronize()
        report.update(complete=True,passed=True,parameters=220,elements=43827200,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),allocator_cap_bytes=4*2**30)
        publish()
    finally:dist.destroy_process_group()
    signal.alarm(0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
