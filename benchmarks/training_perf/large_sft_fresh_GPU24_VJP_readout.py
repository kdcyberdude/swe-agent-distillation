"""Closed two-card VJP pilot; original finite/replica/resource checks retained."""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_GPU24_VJP_model as model
    from . import large_sft_fresh_GPU4_VJP_readout as parent
except ImportError:
    import large_sft_fresh_GPU24_VJP_model as model
    import large_sft_fresh_GPU4_VJP_readout as parent

base=model.base
SEAMS=[("==(rank==4)","==(rank in (2,4))"),
    ("(9216 if rank==4 else 0)","{2:10944,4:9216}.get(rank,0)")]


def source():
    original=parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


parent_model=SimpleNamespace(**{**vars(model.parent),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'parent':parent_model},'validate_plan')
reader_model=SimpleNamespace(**{**vars(model),'parent':parent.reader_model.parent,'validate_plan':closed_validate})
namespace={**parent.validate_results.__globals__,'model':reader_model}
exec(compile(source(),__file__+':same_deep_checks_and_actual_two_card_counts','exec'),namespace)
validate_results=namespace['validate_results']
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_pilot=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'read_model':read_model},'closed')


def closed(directory):
    directory=Path(directory);report=read_pilot(directory)
    job=base.read(directory/'job.json');plan=base.read(job['command'][job['command'].index('--plan')+1])
    for rank in range(6):
        result=base.read(directory/'worker'/f'rank{rank}.result.json')
        assert 'actual_GPU2_VJP_inputs' not in result and 'host_relay_request_waits' not in result
    return {**report,'schema':'large_sft_fresh_GPU24_VJP_model_readout_v1','scope':__doc__,
        'GPU2_frozen_VJP_operation':plan['GPU2_frozen_VJP_operation'],
        'original_update_validation_and_owned_gradient_diagnostics_retained':True,
        'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
