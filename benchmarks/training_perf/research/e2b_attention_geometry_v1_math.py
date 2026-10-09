"""Two prespecified synthetic geometries; same FP64/FP32-bound policy as V1."""
import torch
from e2b_attention_candidate_v1_math import gamma


def operands(dim, window):
    generator = torch.Generator().manual_seed(7317+dim)
    q = (torch.randn(8,64,dim,generator=generator)/4).to(torch.bfloat16)
    k = (torch.randn(1,624,dim,generator=generator)/4).to(torch.bfloat16)
    v = (torch.randn(1,624,dim,generator=generator)/2).to(torch.bfloat16)
    g = (torch.randn(8,64,dim,generator=generator)/16).to(torch.bfloat16)
    positions = torch.arange(560,624)[:,None]; keys = torch.arange(624)[None,:]
    allowed = keys <= positions
    if window: allowed &= keys > positions-window
    mask = torch.zeros(64,624,dtype=torch.bfloat16).masked_fill(~allowed,torch.finfo(torch.bfloat16).min)
    return q,k,v,g,mask


def reference(q,k,v,g,mask):
    q,k,v,g = [x.double() for x in (q,k,v,g)]
    allowed = mask == 0; dim = q.shape[-1]; m = q.shape[-2]; n = k.shape[-2]
    scores = (q @ k.transpose(-1,-2)).masked_fill(~allowed,float('-inf'))
    p = scores.softmax(-1); y = p @ v
    dp = g @ v.transpose(-1,-2); mean = (p*dp).sum(-1,keepdim=True)
    centered = dp-mean; ds = p*centered
    values = {'Y':y,'gQ':ds@k,'gK':(ds.transpose(-1,-2)@q).sum(0,keepdim=True),
        'gV':(p.transpose(-1,-2)@g).sum(0,keepdim=True)}
    aq,ak,av,ag = [x.abs() for x in (q,k,v,g)]
    es = (gamma(dim)*(aq@ak.transpose(-1,-2))).masked_fill(~allowed,0)
    ep = p*torch.expm1(es+es.max(-1,keepdim=True).values)+(gamma(n)+8*2**-24)*p
    ey = ep@av+gamma(n)*((p+ep)@av)
    edp = gamma(dim)*(ag@av.transpose(-1,-2))
    emean = (ep*(dp.abs()+edp)+p*edp).sum(-1,keepdim=True)
    emean += gamma(n)*((p+ep)*(dp.abs()+edp)).sum(-1,keepdim=True)
    ec = edp+emean+2**-24*(dp.abs()+mean.abs()+edp+emean)
    eds = (p+ep)*ec+ep*centered.abs()+2**-24*(p+ep)*(centered.abs()+ec)
    eq = eds@ak+gamma(n)*((ds.abs()+eds)@ak)
    ek_heads = eds.transpose(-1,-2)@aq+gamma(m)*((ds.abs()+eds).transpose(-1,-2)@aq)
    ev_heads = ep.transpose(-1,-2)@ag+gamma(m)*((p+ep).transpose(-1,-2)@ag)
    magnitudes = {'Y':p@av,'gQ':ds.abs()@ak,
        'gK':(ds.abs().transpose(-1,-2)@aq).sum(0,keepdim=True),
        'gV':(p.transpose(-1,-2)@ag).sum(0,keepdim=True)}
    bounds = {'Y':ey,'gQ':eq,
        'gK':ek_heads.sum(0,keepdim=True)+gamma(8)*(magnitudes['gK']+ek_heads.sum(0,keepdim=True)),
        'gV':ev_heads.sum(0,keepdim=True)+gamma(8)*(magnitudes['gV']+ev_heads.sum(0,keepdim=True))}
    return values,magnitudes,bounds
