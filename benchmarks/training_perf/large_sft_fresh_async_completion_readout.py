"""Deep original short-pilot checks and complete native packet observations."""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_async_completion_model as model
    from . import large_sft_fresh_async_diagnostic_readout as parent
except ImportError:
    import large_sft_fresh_async_completion_model as model
    import large_sft_fresh_async_diagnostic_readout as parent

base=model.base
closed_parent=SimpleNamespace(**{**vars(model.parent),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'parent':closed_parent},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_async=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'read_model':read_model},'closed')


def closed(directory):
    directory=Path(directory);report=read_async(directory)
    job=base.read(directory/'job.json');plan=base.read(directory/'sources'/job['source_sha256'][job['command'][job['command'].index('--plan')+1]])
    results=[base.read(directory/'worker'/f'rank{rank}.result.json') for rank in range(6)]
    coverage=model.completion.check_coverage([row['packet_completion'] for row in results],plan['token_stages'])
    assert coverage['measured_updates']==2 and coverage['packet_bounds']==4620 and coverage['native_operation_bounds']==46092
    for result in results:
        proof=result['packet_completion'];first,last=proof['coverage_monotonic_seconds']
        assert first<=result['rows'][1]['start_monotonic_seconds']<result['rows'][-1]['stop_monotonic_seconds']<=last
        for sample in proof['packet_samples']:
            row=result['rows'][sample['repetition']]
            assert row['start_monotonic_seconds']<=sample['enqueue_before_monotonic_seconds']<row['stop_monotonic_seconds']
    return {**report,'schema':'large_sft_fresh_async_completion_pilot_v1','native_operation_coverage':coverage,
        'actual_packet_completion_GPU_execution_verified':True,'sustained600_qualified':False,'MFU_qualified':False,'scope':__doc__}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
