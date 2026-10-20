"""Deep current model closure,33 placements and all18/880 original tensor words."""
import argparse,inspect,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_cache33_model as model
    from . import large_sft_fresh_decode_reuse_readout as parent
except ImportError:
    import large_sft_fresh_cache33_model as model
    import large_sft_fresh_decode_reuse_readout as parent
base=model.base
closed_parent=SimpleNamespace(**{**vars(model.parent),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'parent':closed_parent},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate,'GPU_MLP':model.GPU_MLP})
original_legacy=parent.validate_results.__globals__['legacy']
legacy=SimpleNamespace(**{**vars(original_legacy),'GPU_MLP':model.GPU_MLP,'schedule':model.schedule})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model,'legacy':legacy},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_async=FunctionType(parent.read_async.__code__,{**parent.read_async.__globals__,'read_model':read_model},'closed')
read_completion=FunctionType(parent.read_completion.__code__,{**parent.read_completion.__globals__,'read_async':read_async},'closed')


def source():
    original=inspect.getsource(parent.closed);seams=(("'total_cache_sites':31","'total_cache_sites':33"),
        ("'large_sft_fresh_decode_reuse_readout_v1'","'large_sft_fresh_cache33_readout_v1'"))
    changed=original
    for before,after in seams:assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Retain every original row/observer/finite/gradient/endpoint gate'
    return changed


scope={**parent.closed.__globals__,'model':model,'read_completion':read_completion}
exec(compile(source(),__file__+':same_exact_model_closure_33_cache_sites','exec'),scope)
read_reuse=scope['closed']


def closed(directory):
    report=read_reuse(directory);checked=0
    for rank in range(6):
        result=base.read(Path(directory)/'worker'/f'rank{rank}.result.json')
        for row in result['rows']:
            for document in row['documents']:
                for layer in document['execution']['layers']:
                    cache=layer['value_cache'];index=layer['index']
                    assert cache['lossless_GPU_MLP']==(index in model.GPU_MLP)
                    if index not in model.ADDED.values():continue
                    assert model.ADDED[rank]==index and cache['MLP_codec_encodes']==cache['MLP_codec_decodes']==32
                    assert not cache['floating_point_cache_arithmetic_changed']
                    assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
                    checked+=1
    assert checked==36
    return {**report,'additional_local_cache_layers':list(model.ADDED.values()),'additional_cache_scopes_checked':checked,
        'GPU2_cache32_failure_not_retried':True,'GPU2_storage_and_31_original_cache_sites_preserved':True,
        'MFU_qualified':False,'sustained600_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
