"""Audit cache41/47 words, closed capture lineage and unchanged actual state."""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_global41_model as model
    from . import large_sft_fresh_global47_readout as parent
    from . import large_sft_fresh_attention_metadata as capture
except ImportError:
    import large_sft_fresh_global41_model as model
    import large_sft_fresh_global47_readout as parent
    import large_sft_fresh_attention_metadata as capture

archived=parent.archived_validator(model.parent.validator_source())
archived=FunctionType(archived.__code__,{**archived.__globals__,'_GPU_MLP':model.GPU_MLP},'validate_plan')
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'_current_validate':archived},'validate_plan')
legacy=SimpleNamespace(**{**vars(parent.legacy),'GPU_MLP':model.GPU_MLP,'schedule':model.schedule})
reader_model=SimpleNamespace(**{**vars(model),'parent':parent.reader_model.parent,'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model,'legacy':legacy},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_closed=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'read_model':read_model,'model':model},'closed')


def closed(directory):
    directory=Path(directory);result=read_closed(directory)
    for rank in range(6):
        actual=parent.base.read(directory/'worker'/f'rank{rank}.result.json')
        assert actual['fresh_attention_original_frame_methods_restored_updates']==[0,1,2]
        if rank!=4:assert 'fresh_global47_attention_capture' not in actual;continue
        assert actual['root_anchor_binding']['global_MLP_cache_allowlist']==[41,47]
        for row in actual['rows']:
            for document in row['documents']:
                layers={layer['index']:layer['value_cache'] for layer in document['execution']['layers']}
                assert not layers[42]['lossless_GPU_MLP']
                for index in (41,47):
                    cache=layers[index];assert cache['lossless_GPU_MLP']
                    assert cache['MLP_codec_encodes']==cache['MLP_codec_decodes']==32
                    assert cache['GPU_MLP_encoded_remaining_blocks']==cache['GPU_MLP_encoded_remaining_bytes']==0
    manifest,geometry,evidence,_=capture.load_capture(directory,47)
    assert geometry==(None,32212,4)
    return {**result,'schema':'large_sft_fresh_global41_readout_v1','scope':__doc__,
        'fresh_global47_attention_capture':manifest,'fresh_attention_capture_evidence':evidence,
        'actual_global47_capture_closed_and_warm_only':True,'fresh_global_attention_FP64_qualified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
