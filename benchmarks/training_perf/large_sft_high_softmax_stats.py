"""Operation-only native softmax statistics without unused low-plane stores.

Only the single-BF16 global caller may use this provider. Native exp, FP32
reductions, probabilities and high-plane rounding are unchanged. Alias low to
high after removing its stores; dual-product controls retain the original
provider. Decoder/lifetime and model cost still need separate evidence.
"""
import inspect
from pathlib import Path

try:
    from . import large_sft_native_softmax_stats as parent
except ImportError:
    import large_sft_native_softmax_stats as parent

SEAMS=(
    ('    auto low=at::empty_like(high);','    auto low=high;'),
    ('        Packed hi,lo;','        Packed hi;'),
    ('            lo.val[j] = __float2bfloat16_rn(__fsub_rn(p,__bfloat162float(hi.val[j])));',
     '            // Single-product caller needs no low-plane arithmetic.'),
    ('        reinterpret_cast<Packed*>(low)[offset] = lo;',
     '        // Single-product caller does not read the low plane.'),
)


def transform(original):
    changed=original
    for before,after in SEAMS:
        assert changed.count(before)==2,before
        changed=changed.replace(before,after)
    restored=changed
    for before,after in reversed(SEAMS):restored=restored.replace(after,before)
    assert restored==original,'Native high/probability/statistics math and checks retained'
    return changed


def render(upstream,license_text):
    original=parent.render(upstream,license_text)
    changed=transform(original)
    assert 'sft_high_softmax_stats' not in changed
    return changed.replace('sft_softmax_stats','sft_high_softmax_stats')


def binding_source():
    original=inspect.getsource(parent.bind.__wrapped__)
    before="name='sft_native_softmax_stats'";after="name='sft_high_softmax_stats_v2'"
    assert original.count(before)==1
    return original.replace(before,after,1)


_scope={**vars(parent),'render':render}
exec(compile(binding_source(),__file__+':isolated_high_stats_extension','exec'),_scope)


def bind(torch,upstream,license_path,build_directory):
    directory=Path(build_directory).with_name('native_softmax_high_stats_build_v2')
    return _scope['bind'](torch,upstream,license_path,str(directory))
