"""Qualified arithmetic screen: native bit differences are retained diagnostics.

Within-run replica equality, objective/allocator/lifetime guards, all actual
update finite checks and exact source joins remain mandatory. Matched held-out
seeds and sustained/energy qualification are still required.
"""
import argparse
import inspect
import json
import math
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_GPU4_VJP_model as model
    from . import large_sft_fresh_global47_readout as control
except ImportError:
    import large_sft_fresh_GPU4_VJP_model as model
    import large_sft_fresh_global47_readout as control

parent=control.parent
base=parent.base
SEAMS=[("and not result['selective_fast_VJP']","and result['selective_fast_VJP']==(rank==4)"),
    ("assert stats['fast_calls']==0 and stats['native_calls']>0 and stats['restored']",
     "assert stats['fast_calls']==(9216 if rank==4 else 0) and stats['native_calls']>0 and stats['restored']"),
    ("'selective_fast_VJP':False","'selective_fast_VJP':True")]


def source():
    original=inspect.getsource(parent.validate_results);changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


archived=control.archived_validator(model.validator_source())
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'_current_validate':archived},'validate_plan')
reader_model=SimpleNamespace(**{**vars(model),'parent':control.reader_model.parent,'validate_plan':closed_validate})
namespace={**parent.validate_results.__globals__,'legacy':control.legacy,'model':reader_model}
exec(compile(source(),__file__+':original_deep_checks_actual_GPU4_call_counts','exec'),namespace)
validate_results=namespace['validate_results']
read_model=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'validate_results':validate_results},'closed')


def bitwise_diagnostic(left,right):
    import torch
    from safetensors import safe_open
    with safe_open(str(left),framework='pt',device='cpu') as a,safe_open(str(right),framework='pt',device='cpu') as b:
        names=sorted(a.keys());assert names==sorted(b.keys());different=[]
        for name in names:
            x,y=a.get_tensor(name),b.get_tensor(name);assert x.shape==y.shape and x.dtype==y.dtype
            if not torch.equal(x.reshape(-1).view(torch.uint8),y.reshape(-1).view(torch.uint8)):different.append(name)
    return dict(tensors=len(names),different_tensors=len(different),bitwise_equal=not different,diagnostic_only=True)


def closed(directory):
    directory=Path(directory);report=read_model(directory);job=base.read(directory/'job.json')
    plan=base.read(job['command'][job['command'].index('--plan')+1]);previous=base.read(plan['fresh_cache47_control_plan']['path'])
    native=Path(previous['artifact_directory']);gradients=[];timings=[]
    for rank in range(6):
        actual=base.read(directory/'worker'/f'rank{rank}.result.json');old=base.read(native/f'rank{rank}.result.json')
        assert actual['initial_adapter_sha256']==old['initial_adapter_sha256']
        assert 'actual_GPU4_VJP_inputs' not in actual
        for new,old_row in zip(actual['owned_document_gradients'],old['owned_document_gradients'],strict=True):
            for item in (new,old_row):assert base.sha(item['path'])==item['sha256']
            assert new['repetition']==old_row['repetition']
            gradients.append(dict(rank=rank,repetition=new['repetition'],**bitwise_diagnostic(new['path'],old_row['path'])))
        digests=actual['runtime_digest_profiles'];optimizer=actual['runtime_optimizer_validation_profiles']
        assert [(r['repetition'],r['phase']) for r in digests]==[(rep,phase) for rep in range(3) for phase in ('before','after')]
        assert [r['repetition'] for r in optimizer]==[0,1,2]
        assert all(math.isfinite(r['CPU_call_seconds']) and r['CPU_call_seconds']>=0 for r in (*digests,*optimizer))
        for repetition in (1,2):
            before,after=[r['CPU_call_seconds'] for r in digests if r['repetition']==repetition]
            total=optimizer[repetition]['CPU_call_seconds'];assert total>=after
            timings.append(dict(rank=rank,repetition=repetition,before_digest_seconds=before,after_digest_seconds=after,
                optimizer_validation_and_step_wait_seconds=total-after,all_profiled_update_diagnostics_seconds=before+total))
    endpoint=bitwise_diagnostic(directory/'worker/rank0.training-state.safetensors',native/'rank0.training-state.safetensors')
    assert len(gradients)==18 and endpoint['tensors']==880
    return {**report,'schema':'large_sft_fresh_GPU4_VJP_model_readout_v1','scope':__doc__,
        'GPU4_frozen_VJP_operation':plan['GPU4_frozen_VJP_operation'],'fresh_global_attention_operation':plan['fresh_global_attention_operation'],
        'native_owned_gradient_diagnostics':gradients,'native_endpoint_diagnostic':endpoint,
        'native_bitwise_equality_is_qualification_gate':False,'runtime_diagnostic_profiles':timings,
        'profiled_CPU_spans_include_device_waits':True,'timing_instrumented':True,
        'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
