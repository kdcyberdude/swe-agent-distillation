"""Whole seven-context IPC cost, native primals, and streamed-VJP byte identity."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import statistics
import time


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        while block:=stream.read(2**20):digest.update(block)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--dense',type=Path,required=True)
    parser.add_argument('--extension',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();rank=int(os.environ['LOCAL_RANK'])
    from gpu_queue import UUIDS
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert visible==[UUIDS[i] for i in range(6)] and os.environ['WORLD_SIZE']=='6'
    if rank in (0,2):
        folder=args.capture/f'capture-rank{rank}'
        metadata=json.loads((folder/'metadata.json').read_text())
        peer=json.loads((args.capture/f'capture-rank{2-rank}'/'metadata.json').read_text())
        dense_meta=json.loads((args.dense/'metadata.json').read_text())
        assert sha(folder/'operands.safetensors')==metadata['sha256']
        assert sha(args.dense/'operands.safetensors')==dense_meta['sha256']
        for info in (metadata,dense_meta):
            assert info['scale']==1. and info['dropout']==0. and info['mask_is_none'] and info['is_causal']
    import torch
    import torch.distributed as dist
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(seconds=210))
    world=dist.new_group(backend='gloo',timeout=timedelta(seconds=210))
    data=dist.new_group([0,2],backend='gloo',timeout=timedelta(seconds=30))
    close=dist.new_group([0,2],backend='gloo',timeout=timedelta(seconds=45))
    sample=dist.new_group([0,2],backend='gloo',timeout=timedelta(seconds=210))
    if rank not in (0,2):
        dist.barrier(group=world);dist.destroy_process_group();return
    from safetensors.torch import load_file
    import small_sft_compressible as storage
    import small_sft_gradient_layout as provider
    import small_sft_partial_heads as partial
    import small_sft_head_pair_mirror as mirror
    from small_sft_head_pair_streamed import HeadPair as Streamed
    from small_sft_head_pair_model import SharedArena
    from small_sft_cuda_ipc import Runtime
    from small_sft_cuda_ipc_wire import Wire
    assert torch.cuda.can_device_access_peer(rank,2-rank)
    torch.cuda.set_per_process_memory_fraction(10*2**30/torch.cuda.get_device_properties(rank).total_memory)
    cpu=load_file(str(folder/'operands.safetensors'))
    def restore(name,info,values):
        record=info[name]
        tensor=torch.empty_strided(record['shape'],record['stride'],device='cuda',dtype=values[name].dtype)
        tensor.copy_(values[name]);return tensor
    q,k,v,sparse_g=[restore(n,metadata,cpu) for n in ('query','key','value','incoming')]
    q=q.transpose(1,2);k,v=[a.transpose(1,2).expand_as(q) for a in (k,v)]
    del cpu
    cpu=load_file(str(args.dense/'operands.safetensors'))
    dense_g=restore('incoming',dense_meta,cpu)[:,:q.shape[1]];del cpu
    assert dense_g.shape==sparse_g.shape==q.shape
    extension=storage.load(args.extension);base=storage.Arena(extension,rank=rank)
    arena=SharedArena(base);arena.max_length=max(q.shape[1],peer['query']['shape'][2])
    own=provider.build(torch,column_output=False,arena=arena)
    selected=partial.build(torch,heads=7 if rank==2 else 1,arena=arena)
    library=Path(torch.__file__).parents[1]/'nvidia/cu13/lib/libcudart.so.13'
    wire=Wire(torch,dist,data,close,device=rank,peer=2-rank,capacity=128*2**20,runtime=Runtime(library))
    args.output.mkdir(parents=True,exist_ok=True)
    destination=args.output/f'rank{rank}.json'
    report=dict(rank=rank,GPU_UUID=visible[rank],own_T=q.shape[1],peer_T=peer['query']['shape'][2],
        actual_sparse_capture_sha256=metadata['sha256'],dense_incoming_sha256=dense_meta['sha256'],
        scope='Seven independent attention contexts with retained actual global34 Q/K/V for each real0/2 document. First2 use retained source2 dense incoming (prefix-cropped on receiver); last5 use each owner actual global34 incoming. Repeated Q/K/V and cross-fixture dense upstream are explicit component inputs, not an actual seven-layer learner, useful32K occupancy, quality or MFU evidence. Full native FWDs, VJPs, packing/IPC/CPUcredits/cache cleanup and final synchronization are timed. Default six-rank NCCL world retained; attention payloads use unchanged one-slot CUDA IPC Wire.',
        provider=own.proof,partial=selected.proof,cases={},numerical={})
    def write():destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    def metric(a,b):
        norm=error=maximum=peak=0.;same=True;heads=[]
        for head in range(a.shape[2]):
            aa,bb=a[:,:,head].float(),b[:,:,head].float();delta=aa-bb
            assert bool(torch.isfinite(aa).all() & torch.isfinite(bb).all())
            n=float(bb.square().sum(dtype=torch.float64));e=float(delta.square().sum(dtype=torch.float64))
            m=float(delta.abs().max());p=float(bb.abs().max())
            relative=(e/n)**.5 if n else 0. if not e else float('inf')
            heads.append(dict(head=head,relative_L2=relative,max_error=m))
            norm+=n;error+=e;maximum=max(maximum,m);peak=max(peak,p)
            same &= torch.equal(a[:,:,head].view(torch.uint8),b[:,:,head].view(torch.uint8))
        relative=(error/norm)**.5 if norm else 0. if not error else float('inf')
        scaled=maximum/peak if peak else 0. if not maximum else float('inf')
        assert relative<=.02 and scaled<=.20
        return dict(finite=True,relative_L2=relative,max_error_over_reference_peak=scaled,byte_equal=same,per_head=heads)
    native={};old={};last_mirror=None
    try:
        yref,lref=own.forward(q,k,v)
        for name,g in [('dense',dense_g),('sparse',sparse_g)]:native[name]=own.backward(g,q,k,v,yref,lref)
        def epoch(mode,numerical=False):
            nonlocal last_mirror
            state=(mirror.Mirror(torch,source=rank==2,length=q.shape[1],peer_length=peer['query']['shape'][2])
                   if mode=='mirror' else None)
            frames=[];primals=[];checks=[]
            for index in range(7):
                if mode=='native':body=own
                else:
                    cls=mirror.HeadPair if mode=='mirror' else Streamed
                    body=cls.__new__(cls)
                    mirror.cohort.Original.__init__(body,torch,dist,None,rank,own,selected)
                    body.peer_length,body.wire=peer['query']['shape'][2],wire
                    if state is not None:body.mirror,body.index=state,index
                y,lse=body.forward(q,k,v)
                if numerical:
                    assert torch.equal(y.view(torch.uint8),yref.view(torch.uint8))
                    assert torch.equal(lse.view(torch.uint8),lref.view(torch.uint8))
                frames.append(body);primals.append((y,lse))
            for index in range(6,-1,-1):
                name='dense' if index<2 else 'sparse';g=dense_g if index<2 else sparse_g
                gradients=frames[index].backward(g,q,k,v,*primals[index])
                if numerical:
                    values={key:metric(a,b) for key,a,b in zip(('dQ','dK_per_head','dV_per_head'),gradients,native[name])}
                    for key,a,b in zip(('dK_HF_sum','dV_HF_sum'),gradients[1:],native[name][1:]):
                        values[key]=metric(a.sum(2,keepdim=True),b.sum(2,keepdim=True))
                    if mode=='old' and name not in old:old[name]=gradients
                    if mode=='mirror':
                        assert all(a.stride()==b.stride() for a,b in zip(gradients,old[name]))
                        assert all(all(torch.equal(a[:,:,head].view(torch.uint8),b[:,:,head].view(torch.uint8))
                            for head in range(8)) for a,b in zip(gradients,old[name]))
                    checks.append(dict(index=index,regime=name,native_differences=values,
                        old_streamed_bytes_equal=mode=='mirror'))
                del gradients
            if state is not None:
                state.close();last_mirror=state.receipt()
                assert state.epochs==1 and state.forwards==state.backwards==7 and state.cache_bytes()==0
                if rank==0:assert state.KV_producers==3 and state.KV_reuses==4
            return checks
        for mode in ('old','mirror'):
            dist.barrier(group=sample);torch.cuda.synchronize()
            report['numerical'][mode]=epoch(mode,True);torch.cuda.synchronize();write()
        old.clear();native.clear();del yref,lref
        for mode in ('native','mirror'):epoch(mode)
        torch.cuda.synchronize()
        for label,mode in [('control_before','native'),('mirror','mirror'),('control_after','native')]:
            samples=[]
            for _ in range(7):
                dist.barrier(group=sample);torch.cuda.synchronize()
                begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                started=time.monotonic();begin.record();epoch(mode)
                end.record();end.synchronize();torch.cuda.synchronize()
                samples.append(dict(wall_seconds=time.monotonic()-started,event_seconds=begin.elapsed_time(end)/1000))
            peers=[None,None];dist.all_gather_object(peers,dict(rank=rank,samples=samples),group=sample)
            joint={clock:[max(p['samples'][i][clock+'_seconds'] for p in peers) for i in range(7)] for clock in ('event','wall')}
            report['cases'][label]=dict(per_rank=peers,pair_max_seconds=joint);write()
        weighted={}
        for clock in ('event','wall'):
            for name,reduce in [('mean',statistics.mean),('median',statistics.median)]:
                a,b,c=[reduce(report['cases'][label]['pair_max_seconds'][clock]) for label in ('control_before','mirror','control_after')]
                saving=min(a,c)-b;drift=abs(a-c)
                weighted[clock+'_'+name]=dict(control_before=a,candidate=b,control_after=c,saving_seconds=saving,
                    drift_seconds=drift,passed=saving>max(.037289,drift,.01*min(a,c)))
        stats=torch.cuda.memory_stats();physical=extension.stats();ipc=wire.buffers.allocated_peak
        assert stats['num_alloc_retries']==stats['num_ooms']==0
        assert stats['reserved_bytes.all.peak']+physical['peak_bytes']+ipc<=12*2**30
        report.update(completed=True,weighted=weighted,last_mirror=last_mirror,
            all_native_primals_byte_exact=True,all_mirrored_gradients_byte_equal_streamed=True,
            allocator={k:stats[k] for k in ('reserved_bytes.all.peak','num_alloc_retries','num_ooms')},
            external_before_close=physical,IPC_peak_bytes=ipc,
            combined_peak_bytes=stats['reserved_bytes.all.peak']+physical['peak_bytes']+ipc,
            eligible_for_FP32=all(x['passed'] for x in weighted.values()),model_qualified=False)
        write()
    finally:
        wire.close();report['wire']=wire.receipt();base.close();report['external_after_close']=extension.stats();write()
    clean=report['external_after_close']
    assert clean['verified_compressed_allocations']==3 and clean['live_bytes']==clean['live_allocations']==clean['cleanup_errors']==0
    dist.barrier(group=world);dist.destroy_process_group()
    if rank==0:print(json.dumps(dict(completed=True,weighted=report['weighted'],eligible_for_FP32=report['eligible_for_FP32'])))


if __name__=='__main__':main()
