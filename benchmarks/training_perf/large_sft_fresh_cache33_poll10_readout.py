"""Original exact tensor/work/storage closure with actual10ms observer binding."""
import argparse,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_cache33_poll10_model as model
    from . import large_sft_fresh_cache33_readout as parent
except ImportError:
    import large_sft_fresh_cache33_poll10_model as model
    import large_sft_fresh_cache33_readout as parent
base=model.base
closed_parent=SimpleNamespace(**{**vars(model.parent),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'parent':closed_parent},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_async=FunctionType(parent.read_async.__code__,{**parent.read_async.__globals__,'read_model':read_model},'closed')
read_completion=FunctionType(parent.read_completion.__code__,{**parent.read_completion.__globals__,'read_async':read_async},'closed')
read_reuse=FunctionType(parent.read_reuse.__code__,{**parent.read_reuse.__globals__,'model':model,'read_completion':read_completion},'closed')
read_storage=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'model':model,'read_reuse':read_reuse},'closed')


def closed(directory):
    directory=Path(directory);report=read_storage(directory)
    for rank in range(6):
        proof=base.read(directory/f'worker/rank{rank}.result.json')['packet_completion']
        assert proof['completion_observer_poll_sleep_seconds']==.010 and proof['measurement_only_poll_delay_changed']
        assert proof['inter_GPU_progress_polling_changed'] is False
    return {**report,'schema':'large_sft_fresh_cache33_poll10_readout_v1','all6_actual10ms_observer_bindings_verified':True,
        'hardware_PM_and_owner_checks_unchanged':True,'observer_causal_speedup_proven':False,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
