"""Native-recipe calibration: swap documents0/2 between5090/4090 ranks.

Same six documents, masks, global objective, providers and original gates.
Peer receive sizes follow the new physical placement; arithmetic is unchanged.
"""
import inspect
import os
from pathlib import Path
from contextlib import contextmanager
from types import FunctionType

try:
    from . import large_sft_native_warm_gradient_capture as parent
    from . import large_sft_score_delta_attention as statistics
except ImportError:
    import large_sft_native_warm_gradient_capture as parent
    import large_sft_score_delta_attention as statistics

base=parent.base
DOCUMENTS=(2,1,0,3,4,5)
LENGTHS=(32140,32101,32212,32142,32078,32157)


def validate_fixture(plan):
    reference=plan['native_original_inputs'];assert base.sha(reference['path'])==reference['sha256']
    original=base.read(reference['path']);current=base.read(plan['inputs'])
    assert tuple(plan['native_document_by_rank'])==DOCUMENTS
    assert current=={**original,'examples':[original['examples'][i] for i in DOCUMENTS]}
    assert tuple(len(x['input_ids']) for x in original['examples'])==LENGTHS
    assert plan['operation']['actual_tokens']==[LENGTHS[i] for i in DOCUMENTS]
    assert sum(len(x['input_ids'])-x['loss_start'] for x in current['examples'])==current['global_target_tokens']==2027
    return current


def validate_plan(plan):
    validate_fixture(plan)
    # The original validator fixes canonical document order. Validate its full
    # recipe, then retain this explicitly checked physical-placement order.
    parent.validate_plan({**plan,'operation':{**plan['operation'],'actual_tokens':list(LENGTHS)}})
    return plan


@contextmanager
def state_binding(plan):
    original=statistics.state;source=inspect.getsource(original)
    before='lengths = (32140,32101,32212,32142,32078,32157)';after='lengths = _placement_lengths'
    assert source.count(before)==1
    changed=source.replace(before,after);assert changed.replace(after,before)==source
    scope={**vars(statistics),'_placement_lengths':tuple(plan['operation']['actual_tokens'])}
    exec(compile(changed,__file__+':physical_peer_lengths','exec'),scope)
    selected=scope['state'];proof=dict(calls=0,restored=False,source_inverse=True)
    def state(torch):
        proof['calls']+=1;return selected(torch)
    statistics.state=state
    try:yield proof
    finally:
        assert statistics.state is state;statistics.state=original;proof['restored']=True


def rank_main(plan,output):
    rank=int(os.environ['LOCAL_RANK']);proof={}
    try:
        with state_binding(plan) as proof:return parent.rank_main(plan,output)
    finally:
        base.write(output/f'rank{rank}.native_placement.json',dict(rank=rank,document=DOCUMENTS[rank],
            document_by_rank=list(DOCUMENTS),actual_tokens_by_rank=plan['operation']['actual_tokens'],
            original_inputs=plan['native_original_inputs'],state_scope=proof,
            providers_and_arithmetic_unchanged=True,global_batch_masks_and_weighting_unchanged=True,
            MFU_qualified=False,training_quality_qualified=False))


main=FunctionType(parent.main.__code__,{**vars(parent),'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
if __name__=='__main__':main()
