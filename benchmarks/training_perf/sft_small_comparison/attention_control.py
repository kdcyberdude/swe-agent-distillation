"""Pair stock BF16 SDPA and the admitted FP32 path against actual-input FP64."""
import argparse
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from sft_large_comparison.attention import aligned
from sft_large_comparison.common import write
from large_sft_attention_numerical_v2 import operation_errors


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(exist_ok=False)
    import torch
    from torch.nn.attention import SDPBackend,sdpa_kernel
    from gpu_queue import UUIDS
    if os.environ['CUDA_VISIBLE_DEVICES'].split(',')!=UUIDS:
        raise ValueError('Exclusive canonical GPUs0–5 required')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    reports=[]
    for gpu in range(6):
        torch.cuda.set_device(gpu)
        if str(torch.cuda.get_device_properties(gpu).uuid).lower().removeprefix('gpu-')!=UUIDS[gpu].lower().removeprefix('gpu-'):
            raise ValueError('Actual control GPU differs from lease')
        for dimension in (256,512):
            sample=torch.load(args.input/f'rank{gpu}/attention-{dimension}-actual.pt',map_location='cpu',weights_only=True)
            q,k,v=[sample[name].to(gpu) for name in ('q','k','v')]
            incoming=sample['incoming'].to(gpu)
            mask=None if sample['mask'] is None else sample['mask'].to(gpu)
            a,b,c=[x.double().requires_grad_() for x in (q,k,v)]
            logits=(a@b.transpose(-1,-2))*(sample['scale'] if sample['scale'] is not None else q.shape[-1]**-.5)
            if mask is not None:
                logits=logits.masked_fill(~mask,-torch.inf) if mask.dtype==torch.bool else logits+mask.double()
            reference=logits.softmax(-1)@c
            reference_grad=torch.autograd.grad(reference,(a,b,c),incoming.double())
            pair={}
            for label,fp32 in (('stock_bf16',False),('compatible_fp32',True)):
                operands=[x.detach().requires_grad_() for x in (q,k,v)]
                dtype=torch.float32 if fp32 else torch.bfloat16
                bias=aligned(torch,mask,dtype)
                if bias is not None:bias=aligned(torch,bias.to(dtype))
                backends=[SDPBackend.EFFICIENT_ATTENTION] if fp32 else [SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH]
                with sdpa_kernel(backends):
                    output=torch.nn.functional.scaled_dot_product_attention(*(x.float() if fp32 else x for x in operands),
                        attn_mask=bias,dropout_p=0.,is_causal=False,scale=sample['scale']).to(q.dtype)
                backend_graph=type(output.grad_fn).__name__
                gradients=torch.autograd.grad(output,operands,incoming)
                comparisons={'Y':operation_errors(torch,output,reference,'Y')}
                comparisons.update({name:operation_errors(torch,x,y,name) for name,x,y in zip(('gQ','gK','gV'),gradients,reference_grad)})
                pair[label]=dict(passed=all(r['passed'] for r in comparisons.values()),comparisons=comparisons,
                    autograd_graph=backend_graph)
                del operands,output,gradients
            reports.append(dict(gpu=gpu,uuid=UUIDS[gpu],dimension=dimension,geometry=sample['geometry'],pair=pair))
            write(args.output/'result.json',dict(passed=all(r['pair']['compatible_fp32']['passed'] for r in reports),
                complete=len(reports)==12,reports=reports,policy='Unchanged v3 represented-BF16 relative-L2 and representation-excess thresholds',
                scope='Both native BF16 and candidate FP32 forward/all three input VJPs use the same retained actual operands/upstream and FP64 reference. '
                      'One head/eight query rows/all contributing keys, before GQA aggregation; full-model quality remains unqualified.'))
            if not pair['compatible_fp32']['passed']:
                raise ValueError('Admitted attention candidate failed the retained-input FP64 control')
            del q,k,v,a,b,c,logits,reference,reference_grad,incoming,mask,sample
            torch.cuda.empty_cache()


if __name__=='__main__':main()
