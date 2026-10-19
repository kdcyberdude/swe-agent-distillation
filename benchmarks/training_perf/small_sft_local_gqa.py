"""Native local FlashAttention with shared K/V inputs instead of eight copies.

Pinned Torch cf30153 retains BF16 per-head K/V gradients before its group sum.
Same-input numerical and byte checks remain required before model integration.
"""
from pathlib import Path
from types import ModuleType


def rewrite(source):
    before = '''        # Keep HF's represented BF16 repeat-KV gradient reduction unchanged.
        def repeat(tensor):
            batch, heads, tokens, dimension = tensor.shape
            return tensor[:, :, None, :, :].expand(batch, heads, 8, tokens, dimension).reshape(
                batch, heads * 8, tokens, dimension).transpose(1, 2).contiguous()
        return Flash.apply(query.transpose(1, 2), repeat(key), repeat(value))'''
    after = '''        # Native GQA retains BF16 per-head gradients before its own group sum.
        return Flash.apply(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))'''
    if source.count(before) != 1:
        raise ValueError('Exact original local FlashAttention provider required')
    changed = source.replace(before, after, 1)
    if changed.replace(after, before, 1) != source:
        raise ValueError('Native GQA provider source inverse failed')
    return changed


def create(torch, *, mask, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit native local GQA screen required')
    path = Path(__file__).with_name('small_sft_flash_attention.py')
    module = ModuleType('local_gqa_private_flash')
    module.__file__ = str(path)
    exec(compile(rewrite(path.read_text()), __file__ + ':provider', 'exec'), module.__dict__)
    return module.create(torch, mask=mask, enabled=True)
