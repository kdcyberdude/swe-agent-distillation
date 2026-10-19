"""CPU-only sampled probability-support bound on the retained actual capture."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic()
    metadata = json.loads((args.capture/'metadata.json').read_text())
    operands = args.capture/'operands.safetensors'
    digest = hashlib.sha256()
    with operands.open('rb') as stream:
        while chunk := stream.read(2**20):
            digest.update(chunk)
    assert digest.hexdigest() == metadata['sha256']
    assert metadata['scale'] == 1. and metadata['dropout'] == 0.
    assert metadata['is_causal'] and metadata['mask_is_none']
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with safe_open(str(operands),framework='pt',device='cpu') as handle:
        query,key = [handle.get_tensor(name) for name in ('query','key')]
    assert query.dtype == key.dtype == torch.bfloat16
    length = query.shape[2]
    assert query.shape == (1,8,length,512) and key.shape == (1,1,length,512)
    positions = sorted({(length*i)//8-1 for i in range(1,9)})
    assert len(positions) == 8 and min(positions) >= length//8-1
    keys = key[0,0].double()
    columns = torch.arange(length)
    rows = []
    for head in range(8):
        q = query[0,head,positions].double()
        scores = q@keys.T
        live = columns[None,:] <= torch.tensor(positions)[:,None]
        probability = scores.masked_fill(~live,-torch.inf).softmax(-1)
        sorted_p = probability.sort(dim=-1,descending=True).values
        mass = sorted_p.cumsum(-1)
        squared = sorted_p.square().cumsum(-1)
        assert torch.isfinite(probability).all() and torch.allclose(mass[:,-1],torch.ones(8,dtype=torch.float64),rtol=0,atol=1e-12)
        for index,position in enumerate(positions):
            p = probability[index,:position+1]
            score = scores[index,:position+1]
            top = {}
            for count in (16,32,64,128,256,512,1024):
                end = min(count,position+1)-1
                top[str(count)] = dict(mass=float(mass[index,end]),
                    omitted_probability_relative_L2=float((1-squared[index,end]/squared[index,-1]).clamp_min(0).sqrt()))
            rows.append(dict(head=head,query_position=position,causal_keys=position+1,
                query_RMS=float(q[index].square().mean().sqrt()),score_std=float(score.std(unbiased=False)),
                score_range=[float(score.min()),float(score.max())],
                entropy=float(-(p*torch.where(p>0,p.log(),torch.zeros_like(p))).sum()),
                BF16_zero_fraction=float((p.bfloat16()==0).double().mean()),
                keys_for_99percent_mass=int(torch.searchsorted(mass[index],.99))+1,
                keys_for_1percent_probability_L2_error=int(torch.searchsorted(squared[index],squared[index,-1]*(1-.01**2)))+1,
                top=top))
    assert len(rows) == 64 and not torch.cuda.is_initialized()
    gate = all(row['top']['256']['mass'] >= .99 and row['top']['256']['omitted_probability_relative_L2'] <= .01 for row in rows)
    report = dict(passed=True,CUDA_initialized=False,seconds=time.monotonic()-started,
        capture_sha256=metadata['sha256'],length=length,positions=positions,rows=rows,
        top256_has_sampled_support=gate,
        hypothetical_seven_layer_BF16_value_uint16_index_bytes={str(k):7*8*length*k*4 for k in (64,128,256,512)},
        scope='FP64 QK/softmax on64 sampled late query/head rows from original represented BF16 inputs, causal scale1. Distribution feasibility only; no attention approximation/cache/kernel/training code. Top256 must retain99percent mass and<=1percent probability L2 error in ALLsamples before considering any truncation-based score cache; passing would still require full-coordinate Y/dQ/dK/dV and quality. No new tolerance, omitted credited product, memory admission, performance orMFU claim.')
    with args.output.open('x') as stream:
        stream.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True,seconds=report['seconds'],samples=64,
        top256_has_sampled_support=gate,
        keys99_range=[min(r['keys_for_99percent_mass'] for r in rows),max(r['keys_for_99percent_mass'] for r in rows)],
        keys_L2_range=[min(r['keys_for_1percent_probability_L2_error'] for r in rows),max(r['keys_for_1percent_probability_L2_error'] for r in rows)])))
