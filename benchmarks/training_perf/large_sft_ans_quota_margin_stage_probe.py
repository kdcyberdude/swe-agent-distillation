"""Exact direct-encoder stage with32MiB reserved inside its original quota.

The installed expandable mapper uses20MiB pages. A lower requested Torch
quota is a distinct allocation-admission policy; the original22GiB combined
high-water guard and all native arithmetic/root/gradient checks remain.
"""
from contextlib import contextmanager
from types import SimpleNamespace

try:
    from . import large_sft_ans_gate_up_direct_stage_probe as parent
except ImportError:
    import large_sft_ans_gate_up_direct_stage_probe as parent

MARGIN=32*2**20


@contextmanager
def quota(torch,expected):
    assert type(expected) is int and expected>MARGIN
    original=torch.cuda.set_per_process_memory_fraction
    proof=dict(margin_bytes=MARGIN,calls=[],source_restored=False)
    def constrained(fraction,device=None):
        total=torch.cuda.get_device_properties(device).total_memory
        requested=round(fraction*total)
        assert requested==expected and not proof['calls'],'Unexpected stage quota request'
        original((requested-MARGIN)/total,device)
        actual=round(torch.cuda.get_per_process_memory_fraction(device)*total)
        assert actual==requested-MARGIN
        proof['calls'].append(dict(device=device,original_requested_bytes=requested,lowered_requested_bytes=actual))
    torch.cuda.set_per_process_memory_fraction=constrained
    try:
        yield proof
        assert len(proof['calls'])==1
    finally:
        assert torch.cuda.set_per_process_memory_fraction is constrained
        torch.cuda.set_per_process_memory_fraction=original
        proof['source_restored']=True


def guarded_worker(torch,worker,plan):
    memory=worker.parent.parent.mixed.memory
    external=sum(i%6==5 for i in plan['selected_layer_indices'])*memory.slots(plan['mixed_case']['page_mapping'])*8*memory.PAGE
    expected=22*2**30-external
    def run(plan,output):
        proof={}
        try:
            with quota(torch,expected) as proof:worker.run(plan,output)
        finally:
            path=output/'result.json'
            if path.exists():
                report=worker.base.read(path);report['Torch_quota_rounding_margin']=proof
                worker.base.write(path,report)
    return SimpleNamespace(**{**vars(worker),'run':run})


def validate_settings(plan):
    parent.validate_settings(plan)
    assert plan['ANS_Torch_quota_rounding_margin_bytes']==MARGIN
    return plan


def source():
    original=parent.source()
    before='    worker.validate_plan(plan)\n'
    after=before+'    worker=_guarded_worker(torch,worker,plan)\n'
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_guarded_worker':guarded_worker}
exec(compile(source(),__file__+':same_stage_with_lower_requested_quota','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
