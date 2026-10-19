"""Bounded six-device FP32-attention check on retained actual BF16 operands."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
try:
    from .common import write
except ImportError:
    from common import write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False)
    import torch
    from torch.nn.attention import SDPBackend,sdpa_kernel
    from large_sft_attention_numerical_v2 import operation_errors
    from gpu_queue import UUIDS
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    if os.environ['CUDA_VISIBLE_DEVICES'].split(',')!=UUIDS:
        raise ValueError('Canonical exclusive GPUs0–5 required')
    from attention import aligned
    sample=torch.load(args.input,map_location='cpu',weights_only=True)
    reports=[]
    for gpu in range(6):
        torch.cuda.set_device(gpu)
        if str(torch.cuda.get_device_properties(gpu).uuid).lower().removeprefix('gpu-')!=UUIDS[gpu].lower().removeprefix('gpu-'):
            raise ValueError('Actual numerical-probe UUID differs from the lease')
        q,k,v=[sample[n].cuda().requires_grad_() for n in ('q','k','v')]
        incoming=sample['incoming'].cuda()
        mask=None if sample['mask'] is None else sample['mask'].cuda()
        scale=sample['scale']
        a,b,c=[x.detach().double().requires_grad_() for x in (q,k,v)]
        logits=(a@b.transpose(-1,-2))*(scale if scale is not None else q.shape[-1]**-.5)
        if mask is not None:
            logits=logits.masked_fill(~mask,-torch.inf) if mask.dtype==torch.bool else logits+mask.double()
        ref=logits.softmax(-1)@c
        rg=torch.autograd.grad(ref,(a,b,c),incoming.double())
        bias=aligned(torch,mask,torch.float32)
        if bias is not None:bias=aligned(torch,bias.float())
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            y=torch.nn.functional.scaled_dot_product_attention(q.float(),k.float(),v.float(),attn_mask=bias,
                dropout_p=0.,is_causal=False,scale=scale).to(q.dtype)
        grads=torch.autograd.grad(y,(q,k,v),incoming)
        comparisons={'Y':operation_errors(torch,y,ref,'Y')}
        comparisons.update({name:operation_errors(torch,x,r,name) for name,x,r in zip(('gQ','gK','gV'),grads,rg)})
        reports.append(dict(gpu=gpu,uuid=UUIDS[gpu],comparisons=comparisons,
            passed=all(r['passed'] for r in comparisons.values())))
        write(args.output/'result.json',dict(passed=all(r['passed'] for r in reports),complete=len(reports)==6,
            precision='FP32 efficient attention with BF16 represented input/output gradients',reports=reports))
        if not reports[-1]['passed']:
            raise ValueError('Retained actual-input FP32 attention gate failed')
        del q,k,v,a,b,c,y,ref,logits,grads,rg
        torch.cuda.empty_cache()


if __name__=='__main__':main()
