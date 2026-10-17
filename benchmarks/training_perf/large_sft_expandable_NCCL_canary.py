"""Expandable allocator support plus original220-gradient and stage-P2P bytes.

Reuse the existing bounded six-rank all-to-all/original NCCL AVG proof. Add
both directions of the actual stage chain at1024 and all six natural tails.
This is an allocator/transport canary, not model memory or MFU admission.
"""
import argparse
import inspect
import os
from pathlib import Path

try:
    from . import large_sft_token_gradient_NCCL_probe as parent
except ImportError:
    import large_sft_token_gradient_NCCL_probe as parent

CONFIG='pinned_max_round_threshold_mb:256,expandable_segments:True'
ORDER=(2,0,3,1,4,5)
LENGTHS=(32140,32101,32212,32142,32078,32157)


def expandable_storage(torch,value):
    address=value.data_ptr();device=value.device.index
    segments=torch.cuda.memory_snapshot(include_traces=False)
    matches=[row for row in segments if row['device']==device and row['address']<=address<row['address']+row['total_size']]
    assert len(matches)==1 and matches[0]['is_expandable'] is True,'Actual transport buffer is not expandable storage'
    return True


def stage_packets(namespace):
    torch,dist,rank,report=(namespace[key] for key in ('torch','dist','rank','report'))
    report['expandable_local_gradient_storage']=expandable_storage(torch,namespace['expected_local'])
    report['expandable_reduced_gradient_storage']=expandable_storage(torch,namespace['expected_reduced'])
    records=[]
    for direction,order in (('forward',ORDER),('backward',ORDER[::-1])):
        for width in (1024,*(total%1024 for total in LENGTHS)):
            for source,target in zip(order,order[1:]):
                if rank in (source,target):
                    bits=((torch.arange(width*5376,device=rank,dtype=torch.int32)*17+source*509+width)%65536-32768).to(torch.int16)
                    expected=bits.view(1,width,5376).view(torch.bfloat16)
                    value=expected if rank==source else torch.empty_like(expected)
                    expandable_storage(torch,value)
                    if rank==source:dist.send(value,dst=target)
                    else:
                        dist.recv(value,src=source)
                        assert torch.equal(value.view(torch.int16),expected.view(torch.int16)),'Stage packet bits changed'
                    records.append(dict(direction=direction,width=width,source=source,target=target,
                        role='send' if rank==source else 'recv',expandable_tensor_storage=True,all_packet_bits=True))
                    del bits,expected,value
                dist.barrier()
    report.update(stage_P2P_packets=records,allocator_configuration=os.environ['PYTORCH_ALLOC_CONF'],
        torch_commit=torch.version.git_version,NCCL_version=list(torch.cuda.nccl.version()))
    assert len(records)==(14 if rank in (ORDER[0],ORDER[-1]) else 28)


def source():
    original=inspect.getsource(parent.run)
    before='        dist.barrier();torch.cuda.synchronize()'
    after='        _stage_packets(locals())\n'+before
    assert original.count(before)==1 and after not in original
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


_scope={**vars(parent),'_stage_packets':stage_packets,'__doc__':__doc__}
exec(compile(source(),__file__+':original_AVG_plus_stage_packets','exec'),_scope)
_run=_scope['run']


def run(plan,output):
    assert os.environ.get('PYTORCH_ALLOC_CONF')==CONFIG
    assert plan['allocator_configuration']==CONFIG
    return _run(plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.base.read(args.plan),args.output)
