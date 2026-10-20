"""Full native closure and all actual gradient/state words for expanded reuse."""
import argparse,inspect,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_decode_expand_model as model
    from . import large_sft_fresh_decode_reuse_readout as parent
except ImportError:
    import large_sft_fresh_decode_expand_model as model
    import large_sft_fresh_decode_reuse_readout as parent
base=model.base
closed_parent=SimpleNamespace(**{**vars(model.parent),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'parent':closed_parent},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_async=FunctionType(parent.read_async.__code__,{**parent.read_async.__globals__,'read_model':read_model},'closed')
read_completion=FunctionType(parent.read_completion.__code__,{**parent.read_completion.__globals__,'read_async':read_async},'closed')
BEFORE="""        if rank==2:
            assert sum(context['calls'] for context in look['contexts'])==9*32*6*3
            assert sum(context['prefetched_logical_bytes'] for context in look['contexts'])>0
        else:assert not look['contexts']"""
AFTER="""        layers=next(last-first for card,first,last in plan['token_stages'] if card==rank)
        assert sum(context['calls'] for context in look['contexts'])==layers*32*6*3
        assert sum(context['prefetched_logical_bytes'] for context in look['contexts'])>0"""
SEAMS=[("look['enabled']==(rank==2)","look['enabled']"),(BEFORE,AFTER),
    ('        if rank==2:', '        if rank in model.SELECTED_BY_RANK:'),('model.SELECTED)','model.SELECTED_BY_RANK[rank])'),
    ('model.RESIDENT_BYTES','model.RESIDENT_BY_RANK[rank]'),("retained['misses']==10","retained['misses']==len(model.SELECTED_BY_RANK[rank])"),
    ("'large_sft_fresh_decode_reuse_readout_v1'","'large_sft_fresh_decode_expand_readout_v1'")]


def source():
    original=inspect.getsource(parent.closed);changed=original
    for before,after in SEAMS:assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Every original row/finite/owner/gradient/endpoint gate survives'
    return changed


namespace={**parent.closed.__globals__,'model':model,'read_completion':read_completion}
exec(compile(source(),__file__+':same_closure_declared_extra_storage_domains','exec'),namespace)
closed=namespace['closed']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
