"""Same represented native operands/gradients: fused RMS, native, and FP64."""
import argparse
import json
from pathlib import Path

import small_sft_residual_rms as candidate
import small_sft_rmsnorm as native
from small_sft_residual_rms_capture import ROLES
from small_sft_residual_rms_probe import device_uuid, UUIDS


def validate(torch,output):
    from safetensors.torch import load_file
    metadata = json.loads((output/'rank2.residual-rms-capture.json').read_text())
    assert metadata['complete'] and metadata['hooks_retired'] and metadata['restored']
    assert len(metadata['sampled_indices'])==1024
    assert metadata['full_shapes']['input_layernorm.X']==[1,32212,1536]
    torch.cuda.set_device(2)
    assert device_uuid(torch.cuda.get_device_properties(2).uuid)==UUIDS[2]
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(2).total_memory,2)
    samples = {key:value.to('cuda:2') for key,value in load_file(output/'residual-rms-actual.safetensors').items()}
    norm = native.create(torch,enabled=True)
    fused = candidate.create(torch,enabled=True)
    residuals = {'post_attention_layernorm':'input_layernorm.X',
        'post_feedforward_layernorm':'pre_feedforward_layernorm.X',
        'post_per_layer_input_norm':'PLE.residual'}
    identities = {'input_layernorm':'post_attention_layernorm.G',
        'pre_feedforward_layernorm':'post_feedforward_layernorm.G'}
    rows = []
    for role in ROLES:
        x,w,g = (samples[role+'.'+key] for key in ('X','W','G'))
        post = role in residuals
        skip = samples[residuals[role]] if post else samples[identities[role]]
        expected_y = samples[role+'.Y']+skip if post else samples[role+'.Y']
        pairs = []
        for use_fused in (False,True):
            a = x.detach().requires_grad_()
            if post:
                residual = skip.detach().requires_grad_()
                y = fused(a,w,residual=residual) if use_fused else residual+norm(a,w,1e-6)
                y.backward(g)
                assert torch.equal(residual.grad,g)
            else:
                y,identity = fused(a,w) if use_fused else (norm(a,w,1e-6),a)
                assert identity.data_ptr()==a.data_ptr()
                torch.autograd.backward((y,identity),(g,skip))
            assert torch.equal(y,expected_y),(role,'native model output bytes',use_fused)
            assert torch.equal(a.grad,samples[role+'.dX']),(role,'native model gradient bytes',use_fused)
            pairs.append((y.detach(),a.grad))
        # Independent FP64 graph preserves the BF16 output/input-gradient casts.
        a = x.detach().requires_grad_()
        v = a.double()
        y = (v*(v.square().mean(-1,keepdim=True)+1e-6).pow(-.5)*w.double()).to(torch.bfloat16)
        if post:
            y = skip+y
            y.backward(g)
        else:
            torch.autograd.backward((y,a),(g,skip))
        metrics = []
        for name,actual,reference,limits in (('Y',pairs[1][0],y,(.01,.10)),
                ('dX',pairs[1][1],a.grad,(.02,.20))):
            actual,reference = actual.double(),reference.detach().double()
            assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
            diff = actual-reference
            relative = float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(reference).clamp_min(1e-30))
            peak = float(diff.abs().max()/reference.abs().max().clamp_min(1e-30))
            assert relative<=limits[0] and peak<=limits[1],(role,name,relative,peak)
            metrics.append(dict(name=name,relative_L2=relative,max_error_over_reference_peak=peak))
        rows.append(dict(role=role,post=post,sampled_rows=1024,native_model_Y_dX_bytes_equal=True,FP64=metrics))
    stats = torch.cuda.memory_stats(2)
    assert stats['num_ooms']==stats['num_alloc_retries']==0
    return dict(passed=True,device=2,cases=rows,scope='Actual layer34 warm-update sampled operands and incoming gradients; no timing or MFU claim',
        memory={key:stats[key] for key in ('num_ooms','num_alloc_retries','reserved_bytes.all.peak')})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    result = validate(torch,args.output)
    with (args.output/'residual-rms-actual-result.json').open('x') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
