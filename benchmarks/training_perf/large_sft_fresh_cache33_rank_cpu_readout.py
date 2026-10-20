"""Original18-gradient/880-endpoint checks plus actual per-thread rank affinity."""
import argparse,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_cache33_rank_cpu_model as model
    from . import large_sft_fresh_cache33_readout as parent
except ImportError:
    import large_sft_fresh_cache33_rank_cpu_model as model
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
    directory=Path(directory);report=read_storage(directory);checks=[]
    for rank in range(6):
        result=base.read(directory/f'worker/rank{rank}.result.json');binding=result['rank_cpu_affinity_binding'];expected=model.RANK_CPUs[rank]
        assert binding['rank']==rank and binding['requested']==expected and binding['only_this_process_threads_changed']
        history=result['rank_cpu_affinity_history'];assert [row['repetition'] for row in history]==[0,1,2]
        for row in history:
            assert row['rank']==rank and row['threads'] and all(set(cpus)<=set(expected) for cpus in row['threads'].values())
        checks.append(dict(rank=rank,requested=expected,all_three_actual_update_thread_masks_verified=True))
    return {**report,'schema':'large_sft_fresh_cache33_rank_cpu_readout_v1','rank_CPU_checks':checks,
        'CPU_placement_causal_gain_proven':False,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
