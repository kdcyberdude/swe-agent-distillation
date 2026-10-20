"""Close original SFT diagnostics and the bounded GPU2 trace separately."""
import argparse,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_GPU2_kernel_profile as model
    from . import large_sft_fresh_async_diagnostic_readout as parent
except ImportError:
    import large_sft_fresh_GPU2_kernel_profile as model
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
    results=[base.read(directory/'worker'/f'rank{rank}.result.json') for rank in range(6)]
    assert ['GPU2_kernel_profile' in row for row in results]==[False,False,True,False,False,False]
    proof=results[2]['GPU2_kernel_profile'];assert proof['policy']==model.POLICY and proof['stopped'] and proof['CPU_annotation_windows']==8
    assert proof['record_shapes_retains_inputs_disabled'] and not proof['MFU_qualified'] and not proof['performance_promotion_allowed']
    assert not (directory/'worker/rank2.kernel-profile-incomplete.json').exists()
    for key,name in [('trace','rank2.current-kernels.json'),('operator_table','rank2.current-kernel-table.json')]:
        path=directory/'worker'/name;assert path.resolve()==Path(proof[key]['path']).resolve() and base.sha(path)==proof[key]['sha256']
    assert 0<proof['bytes']==(directory/'worker/rank2.current-kernels.json').stat().st_size<=3*2**30
    return {**report,'schema':'large_sft_fresh_GPU2_kernel_profile_readout_v1','GPU2_kernel_profile':proof,
        'instrumented_kernel_trace_closed':True,'profile_excluded_from_performance_promotion':True,'MFU_qualified':False,'scope':__doc__}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
