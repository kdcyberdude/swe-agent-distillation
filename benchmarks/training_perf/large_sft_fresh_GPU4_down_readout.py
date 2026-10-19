"""Close a passive seven-case down-VJP capture with original pilot checks."""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_GPU4_down_capture as model
    from . import large_sft_fresh_GPU24_VJP_readout as parent
except ImportError:
    import large_sft_fresh_GPU4_down_capture as model
    import large_sft_fresh_GPU24_VJP_readout as parent

base=model.base
pilot=SimpleNamespace(**{**vars(model.pilot),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'pilot':pilot},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_pilot=FunctionType(parent.read_pilot.__code__,{**parent.read_pilot.__globals__,'read_model':read_model},'closed')


def validate_cases(rows):
    assert len(rows)==7 and {row['descriptor']['stem'] for row in rows}==model.STEMS
    for row in rows:
        active=row['actual_compute'];spec=row['descriptor']
        assert spec['shape']==[5376,21504] and row['shape']==[1024,5376] and row['source_stride']==[5376,1]
        assert row['represented_dtype']=='BF16' and row['finite'] and row['nonzero'] and not row['frozen_weights_exported']
        assert active['phase']=='B' and active['repetition']==active['document']==0 and active['start']==30720 and active['end']==31744
        assert base.sha(row['path'])==row['sha256']
        stamp=Path(spec['path']).stat()
        assert [stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns]==spec['checkpoint_stat']
    return rows


def closed(directory):
    directory=Path(directory);report=read_pilot(directory);job=base.read(directory/'job.json')
    path=job['command'][job['command'].index('--plan')+1];plan=base.read(directory/'sources'/job['source_sha256'][path])
    control=base.read(plan['GPU24_VJP_control_plan']['path']);previous=Path(control['queue_directory'])/'worker'
    cases=[];diagnostics=[]
    for rank in range(6):
        result=base.read(directory/'worker'/f'rank{rank}.result.json');capture=result['actual_GPU4_down_VJP_inputs']
        assert capture['reset_warmup_only'] and not capture['measured_update_capture'] and not capture['frozen_weights_exported']
        if rank==4:cases=validate_cases(capture['cases'])
        else:assert not capture['cases']
        old=base.read(previous/f'rank{rank}.result.json')
        assert result['initial_adapter_sha256']==old['initial_adapter_sha256']
        for actual,expected in zip(result['owned_document_gradients'],old['owned_document_gradients'],strict=True):
            assert actual['repetition']==expected['repetition']
            diagnostics.append(dict(rank=rank,repetition=actual['repetition'],
                byte_equal=actual['sha256']==expected['sha256'],diagnostic_only=True))
    return {**report,'schema':'large_sft_fresh_GPU4_down_capture_readout_v1','passed':True,
        'actual_GPU4_down_VJP_inputs':cases,'all_actual_update_and_lifetime_checks_retained':True,
        'GPU24_gradient_byte_diagnostics':diagnostics,'timing_excluded_from_speed_promotion':True,
        'MFU_qualified':False,'training_quality_qualified':False,'scope':__doc__}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
