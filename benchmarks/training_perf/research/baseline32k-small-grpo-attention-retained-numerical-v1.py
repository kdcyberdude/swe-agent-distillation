"""Bounded actual GPU numerical screen; synthetic operation, no GRPO update."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def run(plan, output):
    import hashlib
    assert plan['dispatch_allowed'] and plan['gpus']==[2]
    assert os.environ['CUDA_VISIBLE_DEVICES']==plan['uuid']
    for name,digest in plan['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    from pm_sft_pcie_controller_v1 import inherited_leases,LAB,sample,owner_gate
    inherited_leases(LAB,[plan['uuid']])
    snapshot = sample(LAB)
    graphics = {o['pid'] for o in snapshot['gpus'][2]['owners'] if o['type']=='G'}
    owner_gate(snapshot,2,graphics,set())
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Numerical screen80s')))
    signal.alarm(80)
    import torch
    import e2b_attention_candidate_v2_integration as native
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(2*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    module_path = HERE/'baseline32k-small-grpo-attention-v1.py'
    spec = importlib.util.spec_from_file_location('compact_grpo_attention',module_path)
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    output.mkdir(exist_ok=False)
    thresholds = dict(relative_L2=0.01,coordinate_abs_reference=0.03,coordinate_global_RMS=0.003,outliers=0)
    (output/'declared-thresholds.json').write_text(json.dumps(thresholds,indent=2)+'\n')
    records = []
    from safetensors.torch import load_file
    fixture = load_file(plan['fixture'],device='cuda:0')
    for layer in (0,1,4):
            inputs = [fixture[f'layer{layer}.{name}'] for name in ('query','key','value')]
            incoming = fixture[f'layer{layer}.incoming']
            mask = fixture[f'layer{layer}.mask'].float()
            dim = inputs[0].shape[-1]
            length = inputs[0].shape[2]
            window = None if layer==4 else 512
            assert length==1530 and all(value.dtype==torch.bfloat16 for value in inputs+[incoming])
            represented = [value.float().requires_grad_() for value in inputs]
            q,k,v = represented
            keys,values = k.repeat_interleave(8,dim=1),v.repeat_interleave(8,dim=1)
            scores = torch.matmul(q,keys.transpose(2,3))+mask
            reference = torch.matmul(torch.softmax(scores,dim=-1),values).transpose(1,2).contiguous()
            gradients = torch.autograd.grad(reference,represented,incoming.float())
            references = [reference.detach(),*gradients]
            del reference,gradients,scores,keys,values,represented,q,k,v
            arm_records = {}
            attention_module = SimpleNamespace(layer_idx=7,num_key_value_groups=8,sliding_window=window)
            original = native.attention_forward
            for arm in ('native','candidate'):
                operands = [value.detach().clone().requires_grad_() for value in inputs]
                policy = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=35,sliding_window=512),forward=lambda ids:None)
                if arm=='native':
                    result,_ = original(attention_module,*operands,mask,dropout=0.,scaling=1.)
                    derivatives = torch.autograd.grad(result,operands,incoming)
                else:
                    with candidate.binding(policy,torch,native,enabled=True):
                        result,_ = native.attention_forward(attention_module,*operands,SimpleNamespace(length=length,window=window),dropout=0.,scaling=1.)
                        derivatives = torch.autograd.grad(result,operands,incoming)
                errors = []
                for name,actual,reference in zip(('Y','dQ','dK','dV'),[result,*derivatives],references):
                    actual = actual.detach().float()
                    error = actual-reference
                    rms = reference.square().mean().sqrt()
                    bound = thresholds['coordinate_abs_reference']*reference.abs()+thresholds['coordinate_global_RMS']*rms
                    relative = float(error.square().sum().sqrt()/reference.square().sum().sqrt().clamp_min(1e-30))
                    outliers = int((error.abs()>bound).sum())
                    errors.append(dict(component=name,relative_L2=relative,outliers=outliers,finite=bool(torch.isfinite(actual).all()),max_abs_error=float(error.abs().max()),reference_RMS=float(rms),max_bound_ratio=float((error.abs()/bound.clamp_min(1e-30)).max())))
                arm_records[arm] = errors
                del operands,result,derivatives,actual,error,bound
            records.append(dict(layer=layer,dim=dim,window=window,tokens=length,arms=arm_records))
            del inputs,incoming,references,mask
    passed = all(row['finite'] and row['relative_L2']<=thresholds['relative_L2'] and row['outliers']==0 for case in records for arm in case['arms'].values() for row in arm)
    report = dict(passed=passed,thresholds=thresholds,cases=records,FP64_calls=0,
        scope='Both native FP32 and compact tiled operation versus independent represented-input FP32 full-matrix autograd. Three actual1530-token original TRAIN29 local/global attention geometries with actual native incoming selected-score gradients. Masks are retained tensors, not reconstructed. No full32K numerical, learner fit, quality, Adam or complete-cycle claim.')
    (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    assert passed, 'Retain numerical failures without threshold relaxation'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.run:
        run(json.loads(args.plan.read_text()),args.output)
    else:
        print('{"default_off":true,"GPU_calls":0}')
