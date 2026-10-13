"""Fused forward; dual-BF16 VJP joining GQA heads inside FP32 GEMM reduction.

P/dP/delta/dS remain FP32. Both high and residual operands are retained.
Head reduction order changes; fresh CUDA numerical qualification is required.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

try:
    from . import large_sft_batched_fused_attention as fused_pack
    from . import large_sft_attention as forward_provider
except ImportError:
    import large_sft_batched_fused_attention as fused_pack
    import large_sft_attention as forward_provider

LENGTHS = fused_pack.LENGTHS
BEFORE = '''            qheads = gq.reshape(batch, groups, length, dim)
            inheads = go.reshape(batch, groups, length, dim)
            # Each KV head has the original h0..groups-1 FP32 addition order.
            groupk = groupv = None
            for head in range(groups):
                pk = product(dh[:, head].transpose(1, 2), dl[:, head].transpose(1, 2), qheads[:, head])
                pv = product(ph[:, head].transpose(1, 2), pl[:, head].transpose(1, 2), inheads[:, head])
                if head == 0:
                    groupk, groupv = pk, pv
                else:
                    groupk, groupv = groupk + pk, groupv + pv
                    count("KV_group_adds", 2 * batch)
'''
AFTER = '''            # Join represented head operands without materializing replicated KV.
            # FP32 accumulation across heads differs from ordered per-head adds.
            groupk = product(dh.reshape(batch, groups * length, nkeys).transpose(1, 2),
                             dl.reshape(batch, groups * length, nkeys).transpose(1, 2), gq)
            groupv = product(ph.reshape(batch, groups * length, nkeys).transpose(1, 2),
                             pl.reshape(batch, groups * length, nkeys).transpose(1, 2), go)
'''
SEAMS = (
    ('    tile = 256 if window is None else 1024\n', '    tile = 512 if window is None else 1024\n'),
    ('    batch_size = 2 if window is None else 4\n', '    batch_size = 1 if window is None else 4\n'),
    (BEFORE, AFTER),
    ('ph, pl, qheads, inheads, groupk, groupv, pk, pv', 'ph, pl, groupk, groupv'),
)


def source():
    original = fused_pack.source()
    changed = original
    for before, after in SEAMS:
        if changed.count(before) != 1 or after in changed:
            raise ValueError('Exact joined GQA geometry/contraction seam')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(SEAMS):
        inverse = inverse.replace(after, before, 1)
    if inverse != original:
        raise ValueError('Whole joined source inverse')
    ast.parse(changed)
    return changed


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit joined attention admission required')
    if hashlib.sha256(fused_pack.PROVIDER.read_bytes()).hexdigest() != fused_pack.PROVIDER_SHA:
        raise ValueError('Frozen separate-rounding dS provider changed')
    spec = importlib.util.spec_from_file_location('joined_dS_binding', fused_pack.PROVIDER)
    binding = importlib.util.module_from_spec(spec); spec.loader.exec_module(binding)
    kernel = binding._bind_kernel()
    counter = dict(launches=0, elements=0)
    module = ModuleType('joined_dual_BF16_core')
    module.__package__ = __package__
    module.__dict__['_fused_pack'] = lambda *args: fused_pack._pack(*args[:1], kernel, *args[1:], counter)
    exec(compile(source(), str(Path(__file__).resolve()) + ':joined_core', 'exec'), module.__dict__)
    core = module.create(torch, enabled=True)
    fw = forward_provider.create(torch, enabled=True)
    core.ledger.update(local_forward=0, global_forward=0, fused_forward_calls=0)

    def forward(q, k, v, window):
        with module._empty_fill(torch, core.flags):
            result = fw.forward(q, k, v, window)
        core.ledger['local_forward' if window is not None else 'global_forward'] += 1
        core.ledger['fused_forward_calls'] = fw.ledger['fused_forward_calls']
        return result

    return SimpleNamespace(**{**vars(core), 'forward': forward, 'fused_ledger': counter,
        'candidate_arithmetic': 'Fused FW; FP32 P/dP/delta/dS, dual BF16 high/residual VJP, globalquery512/KVbatch1, joinedGQAhead GEMM reduction includinglocalG2; changedFP32headadditionorder',
        'numerical_qualified': False, 'training_integration_ready': False})
