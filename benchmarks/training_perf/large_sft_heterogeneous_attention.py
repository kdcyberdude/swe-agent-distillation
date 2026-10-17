"""Native forward/local VJP, paired3/5 global-KV backward work sharing.

No query tiles or per-KV contractions change. Remote contiguous operands and
SM89/SM120 differences require fixed numerical and model-quality gates.
All temporary transport tensors are scoped to one VJP; only communicators
survive between layers. The outer attention scope owns their cleanup.
"""
from contextlib import contextmanager
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_fused_local_vjp as native
    from . import large_sft_joined_pack256_attention as packed
    from . import large_sft_run as base
except ImportError:
    import large_sft_fused_local_vjp as native
    import large_sft_joined_pack256_attention as packed
    import large_sft_run as base

PAIRS = ((2,0),(3,1),(4,5))


def merge_gradients(torch,original,remote,local):
    result = tuple(torch.empty_like(x) for x in original)
    for output,from_peer,remaining in zip(result,remote,local):
        count = from_peer.shape[1]
        output[:,:count].copy_(from_peer)
        output[:,count:].copy_(remaining)
    return result


def scope(original):
    @contextmanager
    def binding(*args,**kwargs):
        with original(*args,**kwargs) as pair:
            try:yield pair
            except BaseException:
                pair[0].close(failed=True)
                raise
            else:pair[0].close()
    return binding


def factory(plan):
    original = __import__('baseline32k-large-SFT600-observer-query600-worker-v1').native.run.__globals__['attention_binding']
    def create(torch,*,enabled=False):
        assert enabled is True
        dist = torch.distributed
        assert dist.is_initialized() and dist.get_world_size() == 6
        rank = dist.get_rank()
        assert rank == int(os.environ['LOCAL_RANK']) == torch.cuda.current_device()
        pair = next(pair for pair in PAIRS if rank in pair)
        sender = rank == pair[0]
        peer = pair[1] if sender else pair[0]
        group = None
        for members in PAIRS:
            created = dist.new_group(list(members))
            if rank in members:group = created
        assert group is not None
        core = native.create(torch,enabled=True)
        original_vjp = core.vjp
        compute = inspect.getclosurevars(packed.create(torch,enabled=True).vjp).globals['_compute']
        empty_fill = compute.__globals__['_empty_fill']
        stats = dict(rank=rank,peer=peer,sender=sender,global_vjp_calls=0,
            input_bytes=0,gradient_bytes=0,closed=False,failed_scope=False,
            original_global_query_tiles=256,global_batch_and_weighting_unchanged=True)
        def vjp(q,k,v,incoming,window):
            if window is not None:return original_vjp(q,k,v,incoming,window)
            core.validate(q,k,v,incoming,window=window)
            length = q.shape[2]
            assert length == plan['operation']['actual_tokens'][rank]
            with empty_fill(torch,core.flags),torch.no_grad():
                if sender:
                    inputs = (q[:,:8],k[:,:1],v[:,:1],incoming[:,:,:8])
                    buffers = tuple(x.contiguous() for x in inputs)
                    for value in buffers:dist.send(value,dst=peer,group=group)
                    local = compute(torch,q[:,8:],k[:,1:],v[:,1:],None,incoming[:,:,8:])
                    remote = tuple(torch.empty_like(x,memory_format=torch.contiguous_format) for x in inputs[:3])
                    for value in remote:dist.recv(value,src=peer,group=group)
                    result = merge_gradients(torch,(q,k,v),remote,local)
                else:
                    remote_length = plan['operation']['actual_tokens'][peer]
                    shapes = ((1,8,remote_length,512),(1,1,remote_length,512),
                              (1,1,remote_length,512),(1,remote_length,8,512))
                    buffers = tuple(torch.empty(shape,device=q.device,dtype=q.dtype) for shape in shapes)
                    for value in buffers:dist.recv(value,src=peer,group=group)
                    result = compute(torch,q,k,v,None,incoming)
                    remote = compute(torch,*buffers[:3],None,buffers[3])
                    for value in remote:dist.send(value.contiguous(),dst=peer,group=group)
                stats['global_vjp_calls'] += 1
                stats['input_bytes'] += sum(x.numel()*x.element_size() for x in buffers)
                stats['gradient_bytes'] += sum(x.numel()*x.element_size() for x in remote)
                return result
        def close(*,failed=False):
            stats['failed_scope'] = failed
            if not failed:
                dist.barrier(group=group)
                dist.destroy_process_group(group)
                stats['closed'] = True
            output = Path(os.environ['LARGE_SFT_HETEROGENEOUS_OUTPUT'])
            base.write(output/f'rank{rank}.heterogeneous-attention.json',stats)
        core.vjp = vjp
        core.close = close
        core.heterogeneous_stats = stats
        core.candidate_arithmetic += '; global KV0 VJP moved from4090 to5090; unchanged per-KVquery256/reductions; no cross-document loss mixing'
        return core
    return SimpleNamespace(create=create,binding=scope(original),LENGTHS=native.LENGTHS)
