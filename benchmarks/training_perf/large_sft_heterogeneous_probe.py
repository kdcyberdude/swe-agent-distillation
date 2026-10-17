"""Bounded paired global-VJP work sharing, with real transfer/synchronization.

Both actors use a retained actual32K capture as an operation load. Control:
four independent KV groups each. Candidate:4090 computes three,5090 computes
its four plus the transferred group. Duplicate operation inputs are explicitly
not a six-document training workload and cannot establish useful MFU.
"""
import argparse
from datetime import timedelta
import inspect
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

try:
    from . import large_sft_capture_oracle_probe as raw
    from . import large_sft_joined_pack256_attention as packed
    from . import large_sft_graph_probe as diagnostics
    from . import large_sft_run as base
except ImportError:
    import large_sft_capture_oracle_probe as raw
    import large_sft_joined_pack256_attention as packed
    import large_sft_graph_probe as diagnostics
    import large_sft_run as base


def selected_vjp(operation,q,k,v,incoming,first,last):
    groups = q.shape[1]//k.shape[1]
    values = operation(q[:,first*groups:last*groups],k[:,first:last],v[:,first:last],
                       incoming[:,:,first*groups:last*groups])
    return {h:(values[0][:,(h-first)*groups:(h-first+1)*groups],
               values[1][:,h-first:h-first+1],values[2][:,h-first:h-first+1]) for h in range(first,last)}


def merge(torch,values,kv):
    assert set(values) == set(range(kv))
    return tuple(torch.cat([values[h][i] for h in range(kv)],dim=1) for i in range(3))


def rank_main(plan,output):
    import torch
    import torch.distributed as dist
    from safetensors.torch import load_file
    device = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    assert world == (6 if len(plan['physical_pairs']) == 3 else 2)
    physical = device if world == 6 else plan['physical_pairs'][0][device]
    pair = next(pair for pair in plan['physical_pairs'] if physical in pair)
    rank = pair.index(physical)
    peer = pair[1-rank] if world == 6 else 1-rank
    visible = plan['GPU_UUIDs'] if world == 6 else [plan['GPU_UUIDs'][i] for i in pair]
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == visible
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.cuda.set_device(device)
    properties = torch.cuda.get_device_properties(device)
    assert str(properties.uuid).lower().removeprefix('gpu-') == plan['GPU_UUIDs'][physical].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(12*2**30/properties.total_memory)
    torch.use_deterministic_algorithms(True)
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    dist.init_process_group('nccl',timeout=timedelta(seconds=90),device_id=torch.device('cuda',device))
    group = None
    if world == 6:
        for members in plan['physical_pairs']:
            created = dist.new_group(members,timeout=timedelta(seconds=90))
            if physical in members:group = created
    manifest,geometry,evidence,initial = raw.load_diagnostic_metadata(Path(plan['diagnostic_job']),59)
    window,total,kv = geometry
    assert window is None and kv == 4 and total == 32212
    tensors = []
    for name in ('Q','K','V','gO'):
        meta = manifest['tensors'][name]
        cpu = load_file(meta['path'])[name]
        tensors.append(raw.rebuild(torch,cpu,meta,torch.device('cuda',device)))
        del cpu
    q,k,v,incoming = tensors
    core = packed.create(torch,enabled=True)
    compute = inspect.getclosurevars(core.vjp).globals['_compute']
    empty_fill = compute.__globals__['_empty_fill']
    def operation(q,k,v,go):
        with empty_fill(torch,core.flags),torch.no_grad():
            return compute(torch,q,k,v,None,go)
    parts = (q[:,:8],k[:,:1],v[:,:1],incoming[:,:,:8])
    transfers = tuple(torch.empty_like(x,memory_format=torch.contiguous_format) for x in parts)
    received = tuple(torch.empty_like(x,memory_format=torch.contiguous_format) for x in parts[:3])
    checks = {}
    def control(go):
        return selected_vjp(operation,q,k,v,go,0,4)
    def candidate(go,*,inspect_transfer=False):
        if rank == 0:
            originals = (q[:,:8],k[:,:1],v[:,:1],go[:,:,:8])
            for target,source in zip(transfers,originals):
                target.copy_(source)
                dist.send(target,dst=peer,group=group)
            values = selected_vjp(operation,q,k,v,go,1,4)
            for target in received:dist.recv(target,src=peer,group=group)
            # New caller tensors survive the next transfer and zero test.
            values[0] = tuple(x.clone() for x in received)
            return values
        for target in transfers:dist.recv(target,src=peer,group=group)
        if inspect_transfer:
            checks['transported_BF16_inputs_equal_original_capture'] = all(
                bool(torch.equal(a,b)) for a,b in zip(transfers,parts))
        own = selected_vjp(operation,q,k,v,go,0,4)
        remote = operation(*transfers)
        for value in remote:dist.send(value.contiguous(),dst=peer,group=group)
        return own
    def timed(call):
        dist.barrier();torch.cuda.synchronize()
        started = time.monotonic()
        result = call()
        torch.cuda.synchronize();dist.barrier()
        elapsed = time.monotonic()-started
        return elapsed,result
    _,original = timed(lambda:control(incoming))
    _,balanced = timed(lambda:candidate(incoming,inspect_transfer=True))
    report = dict(rank=rank,physical_gpu=physical,physical_pair=pair,simultaneous_pairs=plan['physical_pairs'],schema='large_sft_heterogeneous_operation_v2',
        MFU_qualification=False,training_quality_qualified=False,duplicate_operation_input_load_only=True,
        actual_capture_sha256=evidence,original_initial_adapter_sha256=initial['initial_adapter_sha256'],
        policy=raw.PREDECLARED_POLICY,source_sha256=plan['source_sha256'],checks=checks)
    if rank == 0:
        report['all_gradient_bytes_equal_control'] = all(bool(torch.equal(original[h][i],balanced[h][i]))
            for h in range(4) for i in range(3))
        selection = dict(positions=raw.positions(total),query_heads=list(range(8)),kv_heads=[0])
        reference = raw.capture_reference(torch,*parts,selection,None)
        report['FP64'] = {}
        for name,values in (('control',original),('balanced',balanced)):
            report['FP64'][name] = {n:raw.operation_errors(torch,raw.numeric.select_samples(x,n,selection),reference[n],n)
                for n,x in zip(('gQ','gK','gV'),values[0])}
        report['selected_FP64_pass'] = all(x['passed'] for arm in report['FP64'].values() for x in arm.values())
        samples = tuple(x[:,:,:2].clone() for x in balanced[0])
        del reference,original
    else:
        del original
    dist.barrier()
    _,zeros = timed(lambda:candidate(torch.zeros_like(incoming) if rank == 0 else incoming))
    if rank == 0:
        report['natural_zero_incoming_pass'] = diagnostics.all_zero(merge(torch,zeros,4))
        report['prior_received_gradient_samples_survive'] = all(bool(torch.equal(a,x[:,:,:2])) for a,x in zip(samples,balanced[0]))
        assert report['selected_FP64_pass'] and report['natural_zero_incoming_pass'] and report['prior_received_gradient_samples_survive']
    else:
        assert checks['transported_BF16_inputs_equal_original_capture']
    del zeros,balanced
    times = {name:[] for name in ('control4plus4','candidate3plus5')}
    for _ in range(3):
        for name,call in (('control4plus4',lambda:control(incoming)),('candidate3plus5',lambda:candidate(incoming))):
            elapsed,value = timed(call);del value
            times[name].append(elapsed)
    report.update(seconds=times,median_seconds={name:statistics.median(values) for name,values in times.items()},
        input_transfer_bytes=sum(x.numel()*x.element_size() for x in transfers),
        gradient_transfer_bytes=sum(x.numel()*x.element_size() for x in received),
        peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
    base.write(output/f'gpu{physical}.result.json',report)
    dist.barrier()
    if group is not None:dist.destroy_process_group(group)
    dist.barrier();dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true');args = parser.parse_args()
    plan = base.read(args.plan)
    assert plan['physical_pairs'] in ([[2,5]],[[2,0],[3,1],[4,5]]) and plan['policy'] == raw.PREDECLARED_POLICY
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest,path
    if args.rank:return rank_main(plan,args.output)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    assert plan['GPU_UUIDs'] == [UUIDS[i] for i in range(6)]
    world = 6 if len(plan['physical_pairs']) == 3 else 2
    visible = plan['GPU_UUIDs'] if world == 6 else [UUIDS[i] for i in plan['physical_pairs'][0]]
    args.output.mkdir(parents=True,exist_ok=False)
    subprocess.run([str(base.ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone',f'--nproc-per-node={world}',
        str(Path(__file__).absolute()),'--rank','--plan',str(args.plan),'--output',str(args.output)],
        env={**os.environ,'CUDA_VISIBLE_DEVICES':','.join(visible),'CUBLAS_WORKSPACE_CONFIG':':4096:8'},
        timeout=240,check=True)


if __name__ == '__main__':main()
