"""Deep original pilot closure plus five real host-MLP field records."""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_host_MLP_capture as model
    from . import large_sft_fresh_async_diagnostic_readout as parent
except ImportError:
    import large_sft_fresh_host_MLP_capture as model
    import large_sft_fresh_async_diagnostic_readout as parent

base=model.base
closed_parent=SimpleNamespace(**{**vars(model.parent),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'parent':closed_parent},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_async=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'read_model':read_model},'closed')


def closed(directory):
    import torch
    from safetensors import safe_open
    directory=Path(directory);report=read_async(directory);records=[]
    for rank in range(6):
        result=base.read(directory/'worker'/f'rank{rank}.result.json');proof=result['root_anchor_binding']['host_MLP_capture']
        assert proof['original_put_restored'] and proof['reset_warmup_only'] and proof['capture_affects_performance_qualification']
        assert [row['layer'] for row in proof['records']]==(list(model.LAYERS) if rank==2 else [])
        for row in proof['records']:
            path=Path(row['path']);assert path.stat().st_size<128*2**20 and base.sha(path)==row['sha256']
            assert row['reset_warmup_only'] and row['original_raw_host_cache'] and not row['frozen_weights_exported']
            assert row['actual_compute']['phase']=='F' and row['actual_compute']['repetition']==row['document']==row['start']==0 and row['end']==1024
            with safe_open(str(path),framework='pt',device='cpu') as file:
                assert set(file.keys())=={name for name,_ in model.FIELDS}
                for name,width in model.FIELDS:
                    value=file.get_tensor(name);assert tuple(value.shape)==(1,1024,width) and value.dtype==torch.bfloat16 and bool(torch.isfinite(value).all())
                    assert row['fields'][name]==dict(shape=list(value.shape),dtype=str(value.dtype))
            alias=directory/'worker/rank2.host_MLP_inputs'/path.name
            assert alias.resolve()==path.resolve() and base.sha(alias)==row['sha256']
            records.append({**row,'producer_path':row['path'],'path':str(alias.absolute())})
    return {**report,'schema':'large_sft_fresh_host_MLP_capture_readout_v1','host_MLP_inputs':records,
        'all5_actual_GPU2_raw_host_MLP_records_retained':True,'capture_excluded_from_performance_promotion':True,
        'MFU_qualified':False,'scope':__doc__}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
