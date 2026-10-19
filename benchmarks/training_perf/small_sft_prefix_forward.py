"""Experimental D512 causal forward using bounded prefix GEMMs and row softmax.

BF16 operands, FP32 score/softmax arithmetic, and BF16 probabilities/output.
This changes rounding relative to the streamed primal and requires numerical
and training-quality qualification before use in a training recipe.
"""
from functools import lru_cache


SOURCE = '''@triton.jit
def normalize(SCORE,P,LSE,T,ROWS,END,START,HEAD,BLOCK:tl.constexpr):
    row=tl.program_id(0)
    head=tl.program_id(1)
    cols=tl.arange(0,BLOCK)
    score=tl.load(SCORE+(head*ROWS+row)*END+cols,cols<END,other=-float('inf'))
    score=tl.where(cols<=START+row,score,-float('inf'))
    maximum=tl.max(score,0)
    weights=tl.exp(score-maximum)
    denominator=tl.sum(weights,0)
    tl.store(P+(head*ROWS+row)*END+cols,(weights/denominator).to(tl.bfloat16),cols<END)
    tl.store(LSE+(HEAD+head)*T+START+row,maximum+tl.log(denominator))
'''


@lru_cache(maxsize=1)
def kernel():
    import linecache
    from types import ModuleType
    import triton
    import triton.language as tl
    name = __file__ + ':normalize'
    linecache.cache[name] = (len(SOURCE), None, SOURCE.splitlines(True), name)
    module = ModuleType('small_sft_prefix_softmax')
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(SOURCE, name, 'exec'), module.__dict__)
    return module.normalize


def probabilities(torch, score, lse, *, length, start, head):
    heads, rows, end = score.shape
    result = torch.empty_like(score, dtype=torch.bfloat16)
    block = 1 << (end - 1).bit_length()
    kernel()[(rows, heads)](score, result, lse, length, rows, end, start, head,
                            block, num_warps=32 if block >= 16384 else 8,
                            enable_fp_fusion=False)
    return result


def forward(torch, query, key, value, *, query_chunk=1024, heads=1):
    if query_chunk not in (256, 512, 1024, 2048) or heads not in (1, 2, 4, 8):
        raise ValueError('Use a bounded query prefix and independent-head batch')
    if (query.ndim != 4 or query.shape[0] != 1 or query.shape[2:] != (8, 512)
            or key.shape != query.shape or value.shape != query.shape
            or not 0 < query.shape[1] <= 32768
            or any(t.dtype != torch.bfloat16 or t.device != query.device
                   or t.stride(-1) != 1 for t in (query, key, value))):
        raise ValueError('Fixed BF16 BSHD 8-head D512 causal contract required')
    length = query.shape[1]
    output = torch.empty_like(query, memory_format=torch.contiguous_format)
    lse = torch.empty((1, 8, length), device=query.device, dtype=torch.float32)
    q, k, v = [t.transpose(1, 2).squeeze(0) for t in (query, key, value)]
    for head in range(0, 8, heads):
        stop = head + heads
        for start in range(0, length, query_chunk):
            end = min(length, start + query_chunk)
            score = torch.bmm(q[head:stop, start:end],
                              k[head:stop, :end].transpose(1, 2), out_dtype=torch.float32)
            p = probabilities(torch, score, lse, length=length, start=start, head=head)
            del score
            result = torch.bmm(p, v[head:stop, :end])
            output[0, start:end, head:stop].copy_(result.transpose(0, 1))
            del p, result
    return output, lse
