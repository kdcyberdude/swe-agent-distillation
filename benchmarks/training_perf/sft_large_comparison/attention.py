"""Packed-QAT Unsloth SDPA compatibility and actual-operand FP64 screens.

GQA is expanded with the standard repeat operation, mask row storage is aligned
without changing values, and efficient SDPA is selected explicitly. No dense
quadratic score matrix or NF4 conversion. Screens use one real query/KV head,
eight real query rows, all contributing keys and its actual incoming gradient.
"""
from pathlib import Path

try:
    from .common import write
except ImportError:
    from common import write


def aligned(torch, mask, dtype=None):
    if mask is None:
        return None
    if mask.dtype==torch.bool:
        bias=torch.zeros(mask.shape,dtype=dtype or torch.bfloat16,device=mask.device)
        mask=bias.masked_fill_(~mask,-torch.inf)
    alignment=8 if mask.dtype in (torch.bfloat16,torch.float16) else 4
    if mask.stride(-1)==1 and mask.stride(-2)%alignment==0:
        return mask
    padding=(-mask.shape[-1])%alignment
    return torch.nn.functional.pad(mask,(0,padding))[...,:mask.shape[-1]]


class EfficientSDPA:
    def __init__(self,torch,output):
        self.torch,self.output=torch,Path(output)
        self.original=torch.nn.functional.scaled_dot_product_attention
        self.done={};self.pending=set();self.calls=0

    def activate(self):
        self.torch.nn.functional.scaled_dot_product_attention=self.forward

    def close(self):
        self.torch.nn.functional.scaled_dot_product_attention=self.original

    def forward(self,q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,scale=None,enable_gqa=False):
        torch=self.torch
        from torch.nn.attention import SDPBackend,sdpa_kernel
        if enable_gqa and q.shape[1]!=k.shape[1]:
            groups=q.shape[1]//k.shape[1]
            k=k.repeat_interleave(groups,1);v=v.repeat_interleave(groups,1)
        mask=aligned(torch,attn_mask,None if attn_mask is None else torch.float32)
        if mask is not None:
            mask=aligned(torch,mask.float())
        grad=torch.is_grad_enabled()
        parts=[]
        for start in range(0,q.shape[1],8):
            stop=min(start+8,q.shape[1])
            bias=mask if mask is None or mask.shape[1]==1 else mask[:,start:stop]
            with torch.enable_grad(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                probe_q=q[:,start:stop].float() if grad else q[:,start:stop].detach().float().requires_grad_()
                part=self.original(probe_q,k[:,start:stop].float(),v[:,start:stop].float(),attn_mask=bias,
                    dropout_p=dropout_p,is_causal=is_causal,scale=scale,enable_gqa=False).to(q.dtype)
            parts.append(part if grad else part.detach())
        out=torch.cat(parts,dim=1)
        self.calls+=1
        dimension=q.shape[-1]
        if grad and out.requires_grad and dimension in (256,512) and dimension not in self.done and dimension not in self.pending:
            self.pending.add(dimension)
            count=min(8,q.shape[-2]);offset=q.shape[-2]-count
            sample=[t[:, :1, -count:].detach().contiguous() if i==0 else t[:, :1].detach().contiguous()
                    for i,t in enumerate((q,k,v))]
            bias=mask
            if bias is not None:
                bias=bias[:, :1, -count:] if bias.shape[-2]>1 else bias[:, :1]
            elif is_causal:
                bias=torch.arange(k.shape[-2],device=q.device)[None,:]<=torch.arange(offset,offset+count,device=q.device)[:,None]
                bias=bias[None,None]
            actual=out[:, :1,-count:].detach().to(q.dtype).clone()
            def screen(incoming):
                go=incoming[:, :1,-count:].detach().contiguous()
                if not bool(go.count_nonzero()):
                    self.pending.remove(dimension)
                    return
                self.screen(dimension,sample,go,bias,scale,actual,dict(query_rows=q.shape[-2],key_rows=k.shape[-2],query_offset=offset))
            out.register_hook(screen)
        return out.to(q.dtype) if grad else out.detach().to(q.dtype)

    def screen(self,dimension,sample,incoming,mask,scale,actual,geometry):
        torch=self.torch
        from torch.nn.attention import SDPBackend,sdpa_kernel
        from large_sft_attention_probe import POLICY
        from large_sft_attention_numerical_v2 import operation_errors as errors
        torch.save(dict(q=sample[0].cpu(),k=sample[1].cpu(),v=sample[2].cpu(),incoming=incoming.cpu(),
                        mask=None if mask is None else mask.cpu(),scale=scale,geometry=geometry),
                   self.output/f'attention-{dimension}-actual.pt')
        with torch.enable_grad():
            q,k,v=[x.double().requires_grad_() for x in sample]
            logits=(q@k.transpose(-1,-2))*(scale if scale is not None else q.shape[-1]**-.5)
            if mask is not None:
                logits=logits.masked_fill(~mask,-torch.inf) if mask.dtype==torch.bool else logits+mask.double()
            reference=logits.softmax(-1)@v
            reference_grad=torch.autograd.grad(reference,(q,k,v),incoming.double())
            operands=[x.detach().requires_grad_() for x in sample]
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                bias=aligned(torch,mask,torch.float32)
                if bias is not None: bias=aligned(torch,bias.float())
                candidate=self.original(*(x.float() for x in operands),attn_mask=bias,dropout_p=0.,is_causal=False,
                    scale=scale,enable_gqa=False).to(sample[0].dtype)
            candidate_grad=torch.autograd.grad(candidate,operands,incoming)
        comparisons={'Y':errors(torch,candidate,reference,'Y'),
            'actual_full_forward_Y':errors(torch,actual,reference,'Y')}
        comparisons.update({name:errors(torch,a,b,name) for name,a,b in zip(('gQ','gK','gV'),candidate_grad,reference_grad)})
        passed=all(row['passed'] for row in comparisons.values())
        record=dict(passed=passed,dimension=dimension,geometry=geometry,policy=POLICY,comparisons=comparisons,
            scope='Actual represented BF16 operands/incoming gradient; eight query rows, one head, complete keys; '
                  'all three input gradients of this sampled sub-operation. Full-model quality remains unqualified.')
        write(self.output/f'attention-{dimension}-FP64.json',record)
        if not passed:
            raise ValueError('Actual-input efficient-SDPA FP64 screen failed: '+str(dimension))
        self.done[dimension]=record
        self.pending.remove(dimension)
