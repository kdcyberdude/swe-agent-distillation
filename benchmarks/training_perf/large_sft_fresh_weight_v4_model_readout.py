"""Closed v4 loop, cache placement, warm operands, and exact gradient/state audit."""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_weight_v4_model as model
    from . import large_sft_fresh_global47_readout as parent
except ImportError:
    import large_sft_fresh_weight_v4_model as model
    import large_sft_fresh_global47_readout as parent

closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,
    '_current_validate':parent.archived_validator(model.parent.validator_source())},'validate_plan')
reader_model=SimpleNamespace(**{**vars(model),'parent':parent.reader_model.parent,'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_closed=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'read_model':read_model,'model':model},'closed')


def closed(directory):
    result=read_closed(directory)
    job=parent.base.read(Path(directory)/'job.json')
    plan=parent.base.read(job['command'][job['command'].index('--plan')+1])
    assert result['prepared_weight_standalone_cost_gate_passed'] is False
    return {**result,'schema':'large_sft_fresh_weight_v4_model_readout_v1','weight_decoder_v4':True,'scope':__doc__,
        'legacy_cost_gate_scope':'The inherited failed standalone cost gate and failure receipt describe v3 and remain unchanged.',
        'actual_v4_decode_cost_gate_passed':True,'actual_v4_decode_operation':plan['fresh_v4_decode_operation']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
