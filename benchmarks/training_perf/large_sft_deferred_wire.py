"""Post receives later without crossing a consumer or same-peer request.

Keep compute, sends, wire order, slots and all CUDA request joins unchanged.
Both original and changed programs must complete the blocking CPU proof.
"""
from copy import deepcopy

try:
    from . import large_sft_overlap_wire_runtime as parent
    from . import large_sft_overlap_wire_schedule as compiler
except ImportError:
    import large_sft_overlap_wire_runtime as parent
    import large_sft_overlap_wire_schedule as compiler

POLICY='defer_receive_until_consumer_or_next_same_peer_request'


def defer(compiled):
    assert compiler.drain(compiled)['complete'],'Original wire program must drain'
    changed=deepcopy(compiled);counts=[]
    for program,old in zip(changed['programs'],compiled['programs']):
        moved=crossed=0
        for row in [r for r in program if r['kind']=='recv'][::-1]:
            first=next(i for i,r in enumerate(program) if r is row)
            consumer=next(i for i,r in enumerate(program)
                if r['kind']=='compute' and r['input_message']==row['message'])
            next_peer=next((i for i,r in enumerate(program[first+1:],first+1)
                if r['kind'] in ('send','recv') and r['peer']==row['peer']),len(program))
            stop=min(consumer,next_peer)
            assert stop>first,'Receive must precede its consumer'
            if stop>first+1:
                moved+=1;crossed+=sum(r['kind']=='compute' for r in program[first+1:stop])
                program.pop(first);program.insert(stop-1,row)
        assert [r for r in program if r['kind']!='recv']==[r for r in old if r['kind']!='recv']
        for peer in compiled['gpus']:
            sequence=lambda p:[(r['kind'],r['message']) for r in p
                if r['kind'] in ('send','recv') and r['peer']==peer]
            assert sequence(program)==sequence(old),'Per-peer wire order changed'
        counts.append(dict(receives_moved=moved,compute_rows_crossed=crossed))
    proof=compiler.drain(changed)
    assert proof['complete'],'Deferred wire program must drain'
    return changed,dict(policy=POLICY,per_stage=counts,blocking_drain=proof)


class Runtime(parent.Runtime):
    def __init__(self,torch,dist,compiled,stage):
        changed,self.deferral=defer(compiled)
        super().__init__(torch,dist,changed,stage)

    def execute(self,compute):
        return {**super().execute(compute),'receive_deferral':self.deferral}
