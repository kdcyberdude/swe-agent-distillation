"""Original exact model closure, sixteen bounded traces and26 actual inputs."""
import argparse,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_GPU0_packet_profile as model
    from . import large_sft_fresh_decode_reuse_readout as parent
except ImportError:
    import large_sft_fresh_GPU0_packet_profile as model
    import large_sft_fresh_decode_reuse_readout as parent
base=model.base
closed_parent=SimpleNamespace(**{**vars(model.parent),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'parent':closed_parent},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_async=FunctionType(parent.read_async.__code__,{**parent.read_async.__globals__,'read_model':read_model},'closed')
read_completion=FunctionType(parent.read_completion.__code__,{**parent.read_completion.__globals__,'read_async':read_async},'closed')
read_reuse=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'model':model,'read_completion':read_completion},'closed')


def closed(directory):
    directory=Path(directory);report=read_reuse(directory);job=base.read(directory/'job.json')
    path=job['command'][job['command'].index('--plan')+1];plan=base.read(directory/'sources'/job['source_sha256'][path])
    results=[base.read(directory/'worker'/f'rank{rank}.result.json') for rank in range(6)]
    for key in ('actual_GPU0_VJP_inputs','GPU0_packet_kernel_profile'):assert [key in row for row in results]==[True,False,False,False,False,False]
    proof=results[0]['GPU0_packet_kernel_profile'];assert proof['policy']==model.POLICY and proof['stopped']
    assert not proof['MFU_qualified'] and not proof['performance_promotion_allowed']
    assert len(proof['packet_windows'])==16 and {(row['phase'],row['start']) for row in proof['packet_windows']}=={(phase,start) for phase in model.POLICY['phases'] for start in model.POLICY['starts']}
    assert not (directory/'worker/rank0.packet-profile-incomplete.json').exists()
    for key,name in (('trace','rank0.packet-kernels.json'),('operator_table','rank0.packet-kernel-table.json')):
        path=directory/'worker'/name;assert path.resolve()==Path(proof[key]['path']).resolve() and base.sha(path)==proof[key]['sha256']
    assert 0<proof['bytes']==(directory/'worker/rank0.packet-kernels.json').stat().st_size<=model.POLICY['trace_max_bytes']
    capture=results[0]['actual_GPU0_VJP_inputs'];assert capture['reset_warmup_only'] and not capture['measured_update_capture'] and not capture['frozen_weights_exported']
    assert len(capture['cases'])==26 and {row['descriptor']['stem'] for row in capture['cases']}==model.STEMS
    for row in capture['cases']:
        assert row['represented_dtype']=='BF16' and row['finite'] and row['nonzero'] and not row['frozen_weights_exported']
        compute=row['actual_compute'];assert compute['repetition']==0 and compute['phase']=='B' and compute['end']-compute['start']==1024
        spec=row['descriptor'];assert spec['path']==plan['checkpoint_identity']['path'] and spec['checkpoint_stat'][1:]==plan['checkpoint_identity']['stat'][1:]
        assert row['shape']==[1024,spec['shape'][0]] and 9<=spec['layer']<21
        path=Path(row['path']);assert path.resolve().is_relative_to((directory/'worker/rank0.actual_VJP_inputs').resolve()) and base.sha(path)==row['sha256']
        with path.open('rb') as file:
            size=int.from_bytes(file.read(8),'little');assert 0<size<=512*2**10
            header=json.loads(file.read(size));tensor=header['incoming']
        assert tensor['dtype']=='BF16' and tensor['shape']==row['shape'] and tensor['data_offsets']==[0,2*1024*spec['shape'][0]]
        assert path.stat().st_size==8+size+tensor['data_offsets'][1]
    return {**report,'schema':'large_sft_fresh_GPU0_packet_profile_readout_v1','GPU0_packet_kernel_profile':proof,
        'actual_GPU0_VJP_inputs':capture,'instrumented_kernel_trace_closed':True,'profile_excluded_from_performance_promotion':True,
        'timing_instrumented':True,'MFU_qualified':False,'training_quality_qualified':False,
        'scope':'Exact original18gradients/880state words,16joined GPU0 forward/backward packet samples and26 actual warm BF16 derivative inputs. Not an update activity budget or throughput promotion.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
