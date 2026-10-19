"""Same expandable packet proof with isolated directional one-CTA wire groups.

Keep every packet, tail, delayed-reader, pending-send and resource gate. Add a
before/after original-world BF16 AVG control and explicit wire-group cleanup.
"""
import argparse
import json
from pathlib import Path

try:
    from . import large_sft_expandable_wire_probe as parent
    from . import large_sft_directional_wire as transport
except ImportError:
    import large_sft_expandable_wire_probe as parent
    import large_sft_directional_wire as transport

base=parent.parent.base


def world_before(torch,dist,rank):
    value=(((torch.arange(4096,device=rank,dtype=torch.int32)*17+rank*13)%127)-63).to(torch.bfloat16)/64
    control=value.clone();dist.all_reduce(control,op=dist.ReduceOp.AVG)
    return value,control,dist.group.WORLD


def world_after(torch,dist,state,output,report):
    from safetensors.torch import save_file
    value,control,world=state;assert dist.group.WORLD is world and dist.get_world_size()==6
    actual=value.clone();dist.all_reduce(actual,op=dist.ReduceOp.AVG)
    bits=torch.equal(actual.view(torch.int16),control.view(torch.int16))
    finite=bool(torch.isfinite(actual).all())
    path=output/'original_world_AVG_control.safetensors'
    save_file(dict(input=value.cpu().contiguous(),before=control.cpu().contiguous(),after=actual.cpu().contiguous()),str(path))
    report['original_world_AVG_control']=dict(path=str(path),sha256=base.sha(path),elements=4096,
        all_bytes_exact=bits,finite=finite,original_world_object_preserved=dist.group.WORLD is world)
    assert bits and finite,'Original world AVG changed after directional wire groups'


BEFORE=parent.BEFORE
AFTER="        _world_state=_world_before(torch,dist,rank)\n"+BEFORE
END='        dist.barrier();torch.cuda.synchronize(rank);dist.destroy_process_group()'
END_AFTER="        report['directional_wire_groups']=runtime.close()\n        _world_after(torch,dist,_world_state,output,report)\n"+END


def source():
    original=parent.source();changed=original
    for before,after in ((BEFORE,AFTER),(END,END_AFTER)):
        assert changed.count(before)==1;changed=changed.replace(before,after,1)
    assert changed.replace(END_AFTER,END,1).replace(AFTER,BEFORE,1)==original
    return changed


def validate_plan(plan):
    compiled=parent.parent.validate_plan(plan)
    assert plan['directional_wire_groups']==dict(phases=['F','B'],min_ctas=1,max_ctas=1,original_world_group_unchanged=True)
    reference=plan['expandable_wire_control_admission'];assert base.sha(reference['path'])==reference['sha256']
    admitted=base.read(reference['path']);assert admitted['admitted'] and admitted['model_allocator_wire_progress_and_storage_admitted']
    return compiled


_scope={**parent._scope,'transport':transport,'validate_plan':validate_plan,'_world_before':world_before,'_world_after':world_after,'__doc__':__doc__}
exec(compile(source(),__file__+':same_packets_directional_groups','exec'),_scope)
run=_scope['run']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
