"""Prospective FP64 intervals for the native Gemma pointwise/reduction fusions.

Each interval includes preserving or eliding native intermediate BF16 stores.
This checks represented-input arithmetic, not model quality or exact eager bits.
"""
import math

U = 2**-24


def exact(x):
    value = x.double()
    return value, value


def rounded(pair):
    import torch
    return tuple(x.to(torch.bfloat16).double() for x in pair)


def boundary(pair):
    import torch
    low, high = pair
    a, b = rounded(pair)
    return torch.minimum(low, a), torch.maximum(high, b)


def fp32(pair):
    import torch
    low, high = pair
    # Two units cover round-to-nearest plus FP64 endpoint arithmetic. All
    # declared fixtures are far from FP32 overflow/underflow.
    error = torch.maximum(low.abs(), high.abs()) * (2*U)
    return low-error, high+error


def add(a, b):
    return fp32((a[0]+b[0], a[1]+b[1]))


def mul(a, b):
    import torch
    values = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    return fp32((torch.minimum(torch.minimum(values[0], values[1]), torch.minimum(values[2], values[3])),
                 torch.maximum(torch.maximum(values[0], values[1]), torch.maximum(values[2], values[3]))))


def negate(a):
    return -a[1], -a[0]


def rms_ideal(x, weight, eps=1e-6):
    import torch
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True)+eps)
    return y if weight is None else y*weight.double()


def rms(a, weight, eps=1e-6):
    import torch
    low, high = a
    square_low = torch.minimum(low.square(), high.square())
    square_low = torch.where((low <= 0) & (high >= 0), 0., square_low)
    square_high = torch.maximum(low.square(), high.square())
    h = low.shape[-1]
    gamma = (h+4)*U/(1-(h+4)*U)
    vlow = (square_low.mean(-1, keepdim=True)+eps)*(1-gamma)
    vhigh = (square_high.mean(-1, keepdim=True)+eps)*(1+gamma)
    scale = ((1-8*U)*torch.rsqrt(vhigh), (1+8*U)*torch.rsqrt(vlow))
    out = mul(a, scale)
    if weight is not None:
        out = mul(boundary(out), exact(weight))
    return boundary(out)


def gelu(x):
    import torch
    gate, up = x.double().chunk(2, dim=-1)
    p = math.sqrt(2/math.pi)*(gate+.044715*gate**3)
    # The same-sign polynomial needs fewer than16 FP32 operations, including
    # constant representation. CUDA13.0 documents tanhf within2 ULP of RN;
    # 8u absolute covers that plus RN-to-real error for |tanh|<=1.
    gamma = 16*U/(1-16*U)
    t = (torch.tanh(p-p.abs()*gamma)-8*U, torch.tanh(p+p.abs()*gamma)+8*U)
    one = torch.ones_like(gate)
    activation = mul(exact(.5*gate), add(exact(one), t))
    interval = mul(boundary(activation), exact(up))
    ideal = .5*gate*(1+torch.tanh(p))*up
    return (ideal,), (rounded(interval),)


def residual(x, residual, weight, next_weight, scalar):
    ideal = (rms_ideal(x.double(), weight)+residual.double())*scalar.double()
    interval = boundary(mul(boundary(add(rms(exact(x), weight), exact(residual))), exact(scalar)))
    return (ideal, rms_ideal(ideal, next_weight)), (rounded(interval), rounded(rms(interval, next_weight)))


def embedding(x, weight):
    import torch
    scale = torch.tensor(math.sqrt(5376), dtype=torch.float64, device=x.device)
    ideal = x.double()*scale
    interval = boundary(mul(exact(x), exact(scale)))
    return (rms_ideal(ideal, weight),), (rounded(rms(interval, weight)),)


def rope_ideal(x, cos, sin, rotary):
    import torch
    a, b = x[..., :rotary].chunk(2, dim=-1)
    c, s = cos.double().unsqueeze(-2), sin.double().unsqueeze(-2)
    return torch.cat((a*c-b*s, b*c+a*s, x[..., rotary:]), -1)


def rope(a, cos, sin, rotary):
    import torch
    first = tuple(x[..., :rotary//2] for x in a)
    second = tuple(x[..., rotary//2:rotary] for x in a)
    c, s = exact(cos.double().unsqueeze(-2)), exact(sin.double().unsqueeze(-2))
    ac, bs = boundary(mul(first, c)), boundary(mul(second, s))
    bc, ass = boundary(mul(second, c)), boundary(mul(first, s))
    left, right = add(ac, negate(bs)), add(bc, ass)
    return rounded(tuple(torch.cat((left[i], right[i], a[i][..., rotary:]), -1) for i in (0, 1)))


def qkv(x, qweight, kweight, cos, sin, head, kvheads, rotary):
    q, k, v = x.split((32*head, kvheads*head, kvheads*head), -1)
    tensors = (q.view(-1, 32, head), k.reshape(-1, kvheads, head), v.reshape(-1, kvheads, head))
    ideals, intervals = [], []
    for i, (value, weight) in enumerate(zip(tensors, (qweight, kweight, None), strict=True)):
        ideal = rms_ideal(value.double(), weight)
        interval = rms(exact(value), weight)
        ideals.append(rope_ideal(ideal, cos, sin, rotary) if i < 2 else ideal)
        intervals.append(rope(interval, cos, sin, rotary) if i < 2 else rounded(interval))
    return tuple(ideals), tuple(intervals)
