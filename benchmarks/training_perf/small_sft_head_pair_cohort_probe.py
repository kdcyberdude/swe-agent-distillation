"""All three real document pairs: native/direct/native with six-GPU maxima."""
import inspect

import small_sft_head_pair_direct_probe as parent
from small_sft_head_pair_cohort import replace


def rewrite(source):
    source = parent.rewrite(source)
    before = """    group=dist.new_group([0,2],backend='nccl',timeout=timedelta(seconds=120))
    host_group=dist.new_group(backend='gloo',timeout=timedelta(seconds=120))
    relay_group=dist.new_group([0,2],backend='gloo',timeout=timedelta(seconds=30))
    close_group=dist.new_group([0,2],backend='gloo',timeout=timedelta(seconds=45))
    if rank not in (0,2):
        dist.barrier(group=host_group);dist.destroy_process_group();return"""
    after = """    host_group=dist.new_group(backend='gloo',timeout=timedelta(seconds=120))
    for receiver,source in PAIRS:
        ranks=sorted((receiver,source))
        groups=(dist.new_group(ranks,backend='nccl',timeout=timedelta(seconds=120)),
                dist.new_group(ranks,backend='gloo',timeout=timedelta(seconds=30)),
                dist.new_group(ranks,backend='gloo',timeout=timedelta(seconds=45)))
        if rank in ranks:group,relay_group,close_group=groups
    assert torch.cuda.can_device_access_peer(rank,PARTNERS[rank])"""
    return replace(source, [
        ('from small_sft_head_pair_direct import HeadPair', 'from small_sft_head_pair_cohort import HeadPair, PAIRS, PARTNERS', 1),
        (before, after, 1),
        ("metadata=json.loads((args.capture/'metadata.json').read_text())\n    path=args.capture/'operands.safetensors'",
         "folder=args.capture/f'capture-rank{rank}'\n    metadata=json.loads((folder/'metadata.json').read_text())\n    peer_metadata=json.loads((args.capture/f'capture-rank{PARTNERS[rank]}'/'metadata.json').read_text())\n    path=folder/'operands.safetensors'", 1),
        ('heads=7 if rank==2 else 1', 'heads=7 if rank in (2,3,4) else 1', 1),
        ('close_group=close_group,cudart=args.cudart)', "close_group=close_group,cudart=args.cudart,peer_length=peer_metadata['query']['shape'][2])", 1),
        ('peer_access=torch.cuda.can_device_access_peer(rank,2 if rank==0 else 0)', 'peer_access=torch.cuda.can_device_access_peer(rank,PARTNERS[rank]),peer=PARTNERS[rank],own_T=q.shape[1],peer_T=peer_metadata[\'query\'][\'shape\'][2]', 1),
        ('Two identical represented retained documents, each owned independently by physicalGPU0/2; isolated operation cost only. Full6lease preserves original visibility/NCCLpath. Other4ranks wait outside timing.',
         'Six actual independent represented documents; physical pairs0/2,1/3,5/4. Unequal document lengths and incoming gradient densities. All6 reserved and active; sample starts synchronize on global CPU Gloo. Isolated operation cost only.', 1),
        ('dist.barrier(group=group);torch.cuda.synchronize()', 'dist.barrier(group=host_group);dist.barrier(group=group);torch.cuda.synchronize()', 1),
        ("report['cases'][label]=dict(per_rank=peers,pair_max_wall_seconds=joint,median_pair_max_wall_seconds=statistics.median(joint))",
         "all_ranks=[None]*6\n            dist.all_gather_object(all_ranks,dict(rank=rank,samples=samples),group=host_group)\n            global_joint=[max(p['samples'][i]['wall_seconds'] for p in all_ranks) for i in range(21)]\n            report['cases'][label]=dict(per_rank=peers,pair_max_wall_seconds=joint,median_pair_max_wall_seconds=statistics.median(joint),global_six_max_wall_seconds=global_joint,median_global_six_max_wall_seconds=statistics.median(global_joint))", 1),
    ])


if __name__ == '__main__':
    scope = {**vars(parent.host.parent), '__doc__': __doc__}
    exec(compile(rewrite(inspect.getsource(parent.host.parent.main)), __file__+':cohort', 'exec'), scope)
    scope['main']()
