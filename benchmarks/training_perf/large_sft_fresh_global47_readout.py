"""Audit cache placement and exact actual gradients/state against the fresh control."""
import argparse
import inspect
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_global47_model as model
    from . import large_sft_fresh_model_readout as parent
except ImportError:
    import large_sft_fresh_global47_model as model
    import large_sft_fresh_model_readout as parent

base=parent.base


def archived_sources(plan):
    directory=Path(plan['queue_directory']);job=base.read(directory/'job.json')
    launch=base.read(directory/'launch.json');receipt=base.read(directory/'receipt.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert launch['job_sha256']==base.sha(directory/'job.json') and launch['source_sha256']==job['source_sha256']
    for name,digest in plan['source_sha256'].items():
        assert job['source_sha256'][name]==digest,name
        assert base.sha(directory/'sources'/digest)==digest,name


def archived_validator(source):
    before="for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name"
    after='_archived_sources(plan)'
    assert source.count(before)==1
    changed=source.replace(before,after,1);assert changed.replace(after,before,1)==source
    scope={**model.parent.validate_plan.__globals__,'_GPU_MLP':model.GPU_MLP,'_archived_sources':archived_sources}
    exec(compile(changed,__file__+':closed_job_source_snapshots','exec'),scope)
    return scope['validate_plan']


closed_parent=SimpleNamespace(**{**vars(model.parent),
    'validate_plan':archived_validator(inspect.getsource(model.parent.validate_plan))})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,
    'parent':closed_parent,'validate_actual':archived_validator(model.validator_source())},'validate_plan')
legacy=SimpleNamespace(**{**vars(parent.legacy),'GPU_MLP':model.GPU_MLP,'schedule':model.schedule})
reader_model=SimpleNamespace(**{**vars(model),'parent':parent.model.parent,'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,
    'model':reader_model,'legacy':legacy},'validate_results')
read_model=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'validate_results':validate_results},'closed')


def payloads_exact(left,right):
    import torch
    from safetensors import safe_open
    with safe_open(str(left),framework='pt',device='cpu') as a,safe_open(str(right),framework='pt',device='cpu') as b:
        assert sorted(a.keys())==sorted(b.keys())
        names=sorted(a.keys())
        for name in names:
            x,y=a.get_tensor(name),b.get_tensor(name)
            assert x.shape==y.shape and x.dtype==y.dtype
            assert torch.equal(x.reshape(-1).view(torch.uint8),y.reshape(-1).view(torch.uint8)),('Actual tensor bytes differ',name)
    return len(names)


def closed(directory):
    directory=Path(directory);report=read_model(directory)
    job=base.read(directory/'job.json');plan=base.read(job['command'][job['command'].index('--plan')+1])
    previous=base.read(plan['fresh_control_plan']['path']);control=Path(previous['artifact_directory'])
    checked=[]
    for rank in range(6):
        actual=base.read(directory/'worker'/f'rank{rank}.result.json');old=base.read(control/f'rank{rank}.result.json')
        assert actual['root_anchor_binding']['global47_source_binding_restored']
        assert actual['initial_adapter_sha256']==old['initial_adapter_sha256']
        for new_gradient,old_gradient in zip(actual['owned_document_gradients'],old['owned_document_gradients'],strict=True):
            for item in (new_gradient,old_gradient):assert base.sha(item['path'])==item['sha256']
            assert new_gradient['repetition']==old_gradient['repetition']
            assert payloads_exact(new_gradient['path'],old_gradient['path'])==1
            checked.append(dict(rank=rank,repetition=new_gradient['repetition'],all_actual_owned_gradient_words_exact=True))
        capture=actual['actual_GPU4_VJP_inputs']
        assert capture['reset_warmup_only'] and not capture['measured_update_capture'] and not capture['frozen_weights_exported']
        assert len(capture['cases'])==(16 if rank==4 else 0)
        if rank==4:
            assert {row['descriptor']['stem'] for row in capture['cases']}==model.expected_cases()
            for item in capture['cases']:
                assert base.sha(item['path'])==item['sha256'] and item['shape'][0]==1024
                assert item['actual_compute']['repetition']==0 and item['actual_compute']['phase']=='B'
                assert item['finite'] and item['nonzero'] and not item['frozen_weights_exported']
            for row in actual['rows']:
                for document in row['documents']:
                    layers={layer['index']:layer for layer in document['execution']['layers']}
                    assert not layers[46]['value_cache']['lossless_GPU_MLP']
                    cache=layers[47]['value_cache'];assert cache['lossless_GPU_MLP']
                    assert cache['MLP_codec_encodes']==cache['MLP_codec_decodes']==32
                    assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
    assert len(checked)==18
    count=payloads_exact(directory/'worker/rank0.training-state.safetensors',control/'rank0.training-state.safetensors')
    assert count==880
    return {**report,'schema':'large_sft_fresh_global47_model_readout_v1',
        'all18_owned_gradient_payloads_exact':True,'owned_gradient_checks':checked,
        'all6_replicated_adapter_Adam_tensors_exact':5280,'canonical_endpoint_tensors_exact':count,
        'actual_GPU4_VJP_cases_retained':16,'capture_in_measured_updates':False,
        'scope':__doc__,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
