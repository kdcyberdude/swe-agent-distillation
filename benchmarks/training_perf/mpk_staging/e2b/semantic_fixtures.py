"""CPU semantic oracle helpers, never a performance or GPU implementation.

Used to pin represented BF16 rounding and proportional RoPE indexing before
implementing persistent tasks. No vLLM imports, device detection or weight loads.
"""
import torch


def rmsnorm(x, weight=None, epsilon=1e-6):
    y=x.float()
    y=y*torch.rsqrt(y.square().mean(-1,keepdim=True)+epsilon)
    if weight is not None:
        y=y.to(weight.dtype)*weight
    return y.to(x.dtype)


def proportional_cache(head_dim, rotary_fraction, theta, position, dtype):
    angles=int(head_dim*rotary_fraction)//2
    exponents=torch.arange(0,2*angles,2,dtype=torch.float32,device='cpu')/head_dim
    inv=1.0/(theta**exponents)
    inv=torch.cat((inv,torch.zeros(head_dim//2-angles,device='cpu')))
    freq=position*inv
    return freq.cos().to(dtype),freq.sin().to(dtype)


def neox_rope(x, cosine, sine):
    # Reference float-intermediate arithmetic of native rotary CUDA kernels.
    left,right=x.float().chunk(2,-1)
    c,s=cosine.float(),sine.float()
    return torch.cat((left*c-right*s,right*c+left*s),-1).to(x.dtype)


def visible_positions(position, window):
    if position < 0 or window < 0:
        raise ValueError('invalid position/window')
    return range(max(0,position-window+1) if window else 0,position+1)


def softcap(x, cap):
    # Three separate BF16 represented operations, matching retained source.
    return torch.tanh(x/cap)*cap
