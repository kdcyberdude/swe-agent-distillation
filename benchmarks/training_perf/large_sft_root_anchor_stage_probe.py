"""Debug-only root-anchor cache stage proof before memory/performance claims.

Reuse the original checkpoint bootstrap, six proxy documents, exact operation
order, selective VJP, allocator meter and per-document BF16 gradient controls.
Forward/reconstructed root hashes synchronize and preclude performance claims.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def validate_settings(plan):
    assert plan['physical_gpu']==3 and plan['selected_layer_indices']==list(range(20,29))
    assert plan['worker_seconds']==600 and plan['host_bound_GiB']==64
    assert plan['root_anchor_stride']==3 and plan['root_hash_debug'] is True and plan['connections']==8
    assert plan['updates']==0
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_settings(json.loads(args.plan.read_text()))
    for name,digest in plan['source_sha256'].items():
        with Path(name).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,name
    assert 'torch' not in sys.modules
    if os.environ.get('LARGE_SFT_ROOT_ANCHOR_READY')!='8':
        env={**os.environ,'CUDA_DEVICE_MAX_CONNECTIONS':'8','CUDA_DEVICE_MAX_COPY_CONNECTIONS':'8',
            'LARGE_SFT_ROOT_ANCHOR_READY':'8','LARGE_SFT_ROOT_ANCHOR_PID':str(os.getpid())}
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),'--plan',str(args.plan),'--output',str(args.output)],env)
    assert os.getpid()==int(os.environ['LARGE_SFT_ROOT_ANCHOR_PID'])
    import torch
    import large_sft_cached_stage_memory_probe as worker
    import large_sft_root_anchor_cache as anchors
    from safetensors import safe_open
    assert not torch.cuda.is_initialized()
    worker.validate_plan(plan)
    with anchors.binding(debug=True) as binding:worker.run(plan,args.output)
    report=worker.base.read(args.output/'result.json');assert report['complete'] and report['passed']
    assert binding['restored'] and sum(r['root_byte_hash_checks'] for r in binding['contexts'])==3456
    assert all(r['stored_forward_root_hashes']==r['root_byte_hash_checks'] and r['all_owners_closed'] for r in binding['contexts'])
    control=plan['root_anchor_gradient_control'];assert worker.base.sha(control['path'])==control['sha256']
    previous=worker.base.read(control['path']);assert previous['complete'] and previous['passed']
    assert previous['selected_layers']==report['selected_layers'] and previous['GPU_MLP']==report['GPU_MLP']
    assert previous['factory']==report['factory'] and previous['inputs']['sha256']==report['inputs']['sha256']
    assert previous['LoRA_B_operation_override']==report['LoRA_B_operation_override']==.001
    assert previous['checkpoint_layer_scalars']['sha256']==report['checkpoint_layer_scalars']['sha256']
    checks=[]
    for actual,expected in zip(report['attempts'],previous['attempts']):
        assert actual['attempt']==expected['attempt']
        a,b=actual['gradients'],expected['gradients'];assert worker.base.sha(a['path'])==a['sha256'] and worker.base.sha(b['path'])==b['sha256']
        with safe_open(a['path'],framework='pt',device='cpu') as left,safe_open(b['path'],framework='pt',device='cpu') as right:
            assert set(left.keys())==set(right.keys())
            for name in left.keys():
                x,y=left.get_tensor(name),right.get_tensor(name)
                assert x.dtype==y.dtype==torch.bfloat16 and x.shape==y.shape
                assert torch.equal(x.view(torch.int16),y.view(torch.int16)),(actual['attempt'],name,'Stage gradient bytes changed')
                checks.append(dict(attempt=actual['attempt'],name=name,all_words_exact=True))
    expected=2*6*sum(2 if index%6==5 else 4 for index in plan['selected_layer_indices'])
    assert len(report['attempts'])==len(previous['attempts'])==2 and len(checks)==expected
    report.update(schema='large_sft_root_anchor_stage_debug_v1',root_anchor_binding=binding,root_anchor_gradient_checks=checks,
        root_anchor_gradient_control=control,debug_hashes_preclude_performance_claim=True,model_integration_admitted=False,
        actual_SFT_FLOPs_credited=0,scope=__doc__)
    worker.base.write(args.output/'result.json',report)


if __name__=='__main__':main()
