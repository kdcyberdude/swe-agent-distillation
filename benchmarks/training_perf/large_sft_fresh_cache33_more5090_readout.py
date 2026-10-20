"""Original33-cache/gradient/state closure plus frozen-weight lifecycle on1/5."""
import argparse,inspect,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_cache33_more5090_model as model
    from . import large_sft_fresh_cache33_readout as parent
except ImportError:
    import large_sft_fresh_cache33_more5090_model as model
    import large_sft_fresh_cache33_readout as parent
base=model.base
closed_parent=SimpleNamespace(**{**vars(model.parent),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'parent':closed_parent},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_async=FunctionType(parent.read_async.__code__,{**parent.read_async.__globals__,'read_model':read_model},'closed')
read_completion=FunctionType(parent.read_completion.__code__,{**parent.read_completion.__globals__,'read_async':read_async},'closed')
SEAMS=[('        if rank==2:\n            retained=', '        if rank in model.SELECTED_BY_RANK:\n            retained='),
    ('sorted(model.SELECTED)','sorted(model.SELECTED_BY_RANK[rank])'),('model.RESIDENT_BYTES','model.RESIDENT_BY_RANK[rank]'),
    ("retained['misses']==10","retained['misses']==len(model.SELECTED_BY_RANK[rank])"),
    ("'total_cache_sites':31","'total_cache_sites':33"),
    ("'large_sft_fresh_decode_reuse_readout_v1'","'large_sft_fresh_cache33_more5090_readout_v1'")]


def source():
    original=inspect.getsource(parent.parent.closed);changed=original
    for before,after in SEAMS:assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original,'All original finite/observer/18gradient/880endpoint gates survive'
    return changed


scope={**parent.parent.closed.__globals__,'model':model,'read_completion':read_completion}
exec(compile(source(),__file__+':same_closure_three_declared_residency_domains','exec'),scope)
read_reuse=scope['closed']
read_storage=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'model':model,'read_reuse':read_reuse},'closed')


def closed(directory):
    report=read_storage(directory);retained={}
    for rank in model.SELECTED_BY_RANK:
        result=base.read(Path(directory)/f'worker/rank{rank}.result.json')
        proof=result['prepared_weights_after_close']['decoded_weight_residency']
        assert proof['misses']==10 and proof['hits']==5750
        retained[str(rank)]=proof
    return {**report,'schema':'large_sft_fresh_cache33_more5090_readout_v1','decoded_weight_residency_by_rank':retained,
        'all_three_actual_residency_lifecycles_verified':True,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
