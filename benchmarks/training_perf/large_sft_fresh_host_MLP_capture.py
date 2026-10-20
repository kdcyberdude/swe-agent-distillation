"""Retain five actual GPU2 host-MLP records during reset warmup only.

Original arithmetic, cache placement, finite/Adam checks and all gradient files
remain unchanged. Capture timings cannot establish a performance improvement.
"""
from contextlib import contextmanager
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_async_diagnostic_model as parent
except ImportError:
    import large_sft_fresh_async_diagnostic_model as parent

base=parent.base
anchors=parent.owned_rank.__globals__['anchors'];roots=anchors.roots
active_execution=parent.worker.__globals__['_make_execution'].__globals__['ACTIVE']
LAYERS=(0,1,2,3,5)
FIELDS=(('gate',21504),('up',21504),('down',5376))
STATE={}


def capture(state,start,fields):
    import torch
    from safetensors.torch import save_file
    assert torch.cuda.current_device()==state.device.index==2 and not state.compressed_GPU_MLP
    row=dict(active_execution['report']['active_overlap_compute'])
    assert row['phase']=='F' and row['repetition']==row['document']==start==0 and row['end']==1024
    assert state.document==0 and state.root_index in LAYERS and state.root_index not in STATE['records']
    values={}
    for name,width in FIELDS:
        value=fields[name];assert value.dtype==torch.bfloat16 and tuple(value.shape)==(1,1024,width) and value.device==state.device
        copied=value.detach().cpu().contiguous();assert copied.dtype==torch.bfloat16 and bool(torch.isfinite(copied).all())
        values[name]=copied
    directory=STATE['output']/'rank2.host_MLP_inputs';directory.mkdir(exist_ok=True)
    path=directory/f'layer{state.root_index}.safetensors';assert not path.exists()
    save_file(values,str(path))
    STATE['records'][state.root_index]=dict(layer=state.root_index,document=0,start=0,end=1024,path=str(path),sha256=base.sha(path),
        fields={name:dict(shape=list(value.shape),dtype=str(value.dtype)) for name,value in values.items()},actual_compute=row,
        reset_warmup_only=True,original_raw_host_cache=True,frozen_weights_exported=False)


def put(original,state,start,fields):
    result=original(state,start,fields)
    if state.device.index==2 and state.root_index in LAYERS and state.document==0 and start==0 and state.root_index not in STATE['records']:
        capture(state,start,fields)
    return result


@contextmanager
def binding(*,debug=False):
    assert not debug
    with anchors.binding(debug=debug) as proof:
        original=roots.cache.Cache.put
        def checked(state,start,fields):return put(original,state,start,fields)
        roots.cache.Cache.put=checked
        try:yield proof
        finally:
            assert roots.cache.Cache.put is checked;roots.cache.Cache.put=original
            proof['host_MLP_capture']=dict(records=[STATE['records'][index] for index in sorted(STATE['records'])],
                original_put_restored=True,reset_warmup_only=True,capture_affects_performance_qualification=True)


worker=parent.worker
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'anchors':SimpleNamespace(binding=binding)},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
outer=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')


def rank_main(plan,output):
    assert not STATE;STATE.update(output=Path(output),records={})
    try:
        outer(plan,output)
        assert set(STATE['records'])==(set(LAYERS) if int(os.environ['LOCAL_RANK'])==2 else set())
    finally:STATE.clear()


METADATA={'host_MLP_control_plan','host_MLP_control_readout'}


def validate_plan(plan):
    reference=parent.pilot.parent.parent.parent.reference
    previous=reference(plan['host_MLP_control_plan']);parent.validate_plan(previous)
    allowed=parent.IDENTITY|METADATA
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in allowed),'Capture must preserve every training arithmetic and resource field'
    control=reference(plan['host_MLP_control_readout']);assert control['passed'] and control['all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained']
    checked=parent.validate_plan({key:value for key,value in plan.items() if key not in METADATA})
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
