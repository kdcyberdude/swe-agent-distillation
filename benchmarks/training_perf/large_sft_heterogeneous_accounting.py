"""Scalar group1 useful-work attribution for the measured3/5KV schedule.

Only the GPU executing a transferred global-attention VJP receives its FLOPs.
Forward, frozen projections, optimizer and global useful update total stay fixed.
This does not by itself qualify an observer interval or training run.
"""
try:
    from .large_sft_heterogeneous_attention import PAIRS
except ImportError:
    from large_sft_heterogeneous_attention import PAIRS


def transferred_global_vjp_flops(tokens):
    assert type(tokens) is int and 1 <= tokens <= 32768
    # Original observer:8*query_heads*head_dimension*causal_pairs for global VJP.
    # Transfer one KV group, containing8 of32 query heads at head_dimension512.
    return 8*8*512*(tokens*(tokens+1)//2)


def redistribute(work,rank,lengths):
    assert rank in range(6) and len(lengths) == 6 and set(work) == set(range(60))
    pair = next(pair for pair in PAIRS if rank in pair)
    sender = pair[0]
    delta = transferred_global_vjp_flops(lengths[sender])*(-1 if rank == sender else 1)
    result = {layer:list(values) for layer,values in work.items()}
    assert all(len(values) == 2 and all(type(value) is int and value >= 0 for value in values)
        for values in result.values())
    for layer in range(5,60,6):
        result[layer][1] += delta
        assert result[layer][1] >= 0
    return result
