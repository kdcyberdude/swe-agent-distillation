"""Isolated physical0/2 attention-pair cost screen, with all six GPUs reserved."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import statistics
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--extension',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    rank=int(os.environ['LOCAL_RANK'])
    if len(visible)!=6 or len(set(visible))!=6 or not all(x.startswith('GPU-') for x in visible) or os.environ.get('WORLD_SIZE')!='6':
        raise ValueError('Original exclusive six-GPU queue allocation required')
    import torch
    import torch.distributed as dist
    from safetensors.torch import load_file
    import small_sft_compressible as storage
    import small_sft_gradient_layout as current
    import small_sft_partial_heads as partial
    from small_sft_head_pair import HeadPair
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(rank).total_memory)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(seconds=120))
    group=dist.new_group([0,2],backend='nccl',timeout=timedelta(seconds=120))
    host_group=dist.new_group(backend='gloo',timeout=timedelta(seconds=120))
    if rank not in (0,2):
        dist.barrier(group=host_group);dist.destroy_process_group();return
    args.output.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((args.capture/'metadata.json').read_text())
    path=args.capture/'operands.safetensors'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==metadata['sha256']
    assert metadata['scale']==1. and metadata['dropout']==0. and metadata['mask_is_none'] and metadata['is_causal']
    cpu=load_file(str(path))

    def restore(name):
        info=metadata[name]
        value=torch.empty_strided(info['shape'],info['stride'],device='cuda',dtype=cpu[name].dtype)
        value.copy_(cpu[name]);return value
    q,k,v,g=[restore(n) for n in ('query','key','value','incoming')]
    q=q.transpose(1,2);k,v=[a.transpose(1,2).expand_as(q) for a in (k,v)]
    extension=storage.load(args.extension)
    arenas=[storage.Arena(extension,rank=rank) for _ in range(2)]
    control=current.build(torch,column_output=False,arena=arenas[0])
    selected=partial.build(torch,heads=7 if rank==2 else 1,arena=arenas[1])
    pair=HeadPair(torch,dist,group,rank,control,selected)

    def execute(candidate):
        y,lse=candidate.forward(q,k,v)
        gradients=candidate.backward(g,q,k,v,y,lse)
        return y,lse,gradients
    report=dict(rank=rank,GPU_UUID=visible[rank],capture_sha256=metadata['sha256'],
        extension_sha256=hashlib.sha256(args.extension.read_bytes()).hexdigest(),provider=selected.proof,
        scope='Two identical represented retained documents, each owned independently by physicalGPU0/2; isolated operation cost only. Full6lease preserves original visibility/NCCLpath. Other4ranks wait outside timing. FullFWD+VJP, packing/transfers/assembly/peercontext included; no fullSFT/quality/MFU claim or mixedFP32 qualification. All per-head BF16gradients returned before nativeHFsum.',cases={})
    destination=args.output/f'rank{rank}.json'
    try:
        expected=execute(control)
        actual=execute(pair)
        native={}
        quantities=[('Y',actual[0],expected[0]),('LSE',actual[1],expected[1])]
        quantities += [(name,a,b) for name,a,b in zip(('dQ','dK_per_head','dV_per_head'),actual[2],expected[2])]
        quantities += [(name,a.sum(2,keepdim=True),b.sum(2,keepdim=True)) for name,a,b in zip(('dK_HF_sum','dV_HF_sum'),actual[2][1:],expected[2][1:])]
        for name,a,b in quantities:
            delta=a.float()-b.float();norm=float(b.float().square().sum(dtype=torch.float64));error=float(delta.square().sum(dtype=torch.float64))
            maximum=float(delta.abs().max());peak=float(b.float().abs().max())
            relative=(error/norm)**.5 if norm else 0. if not error else float('inf')
            scaled=maximum/peak if peak else 0. if not maximum else float('inf')
            native[name]=dict(finite=bool(torch.isfinite(a).all() & torch.isfinite(b).all()),relative_L2=relative,max_error_over_reference_peak=scaled,byte_equal=torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))
            assert native[name]['finite'] and relative<=(.01 if name=='Y' else .02) and scaled<=(.10 if name=='Y' else .20)
        report['native_differences']=native
        del expected,actual,quantities,a,b,delta
        for label,implementation in [('control_before',control),('head_pair',pair),('control_after',control)]:
            samples=[]
            for _ in range(7):
                dist.barrier(group=group);torch.cuda.synchronize()
                begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                started=time.monotonic();begin.record()
                result=execute(implementation)
                end.record();end.synchronize();torch.cuda.synchronize()
                samples.append(dict(wall_seconds=time.monotonic()-started,event_seconds=begin.elapsed_time(end)/1000))
                del result
            peers=[None,None]
            dist.all_gather_object(peers,dict(rank=rank,samples=samples),group=group)
            joint=[max(p['samples'][i]['wall_seconds'] for p in peers) for i in range(7)]
            report['cases'][label]=dict(per_rank=peers,pair_max_wall_seconds=joint,median_pair_max_wall_seconds=statistics.median(joint))
            destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            if rank==0:print(json.dumps(dict(case=label,pair_max_seconds=statistics.median(joint))),flush=True)
        report['allocator']=torch.cuda.memory_stats();report['external_before_close']=extension.stats()
        stats=report['allocator']
        assert stats['num_alloc_retries']==stats['num_ooms']==0
        assert stats['reserved_bytes.all.peak']+report['external_before_close']['peak_bytes']<=12*2**30
        assert not pair.active and pair.context is None
    finally:
        for arena in arenas:arena.close()
        report['external_after_close']=extension.stats()
        destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    clean=report['external_after_close']
    assert clean['live_bytes']==clean['live_allocations']==clean['cleanup_errors']==0 and clean['verified_compressed_allocations']==6
    dist.barrier(group=host_group);dist.destroy_process_group()


if __name__ == '__main__':
    main()
