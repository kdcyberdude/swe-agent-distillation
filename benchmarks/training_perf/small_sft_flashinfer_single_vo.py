"""Privately enable the existing BF16 VO-split helpers for single prefill.

Installed package bytes stay intact. The change removes the repeated QK loop
for BF16 D512; original helpers retain all output columns and F32 accumulators.
"""
EDITS=[
    ('USE_SOFTMAX_VO_SPLIT && is_fp4_type_v<DTypeKV_>;',
     'USE_SOFTMAX_VO_SPLIT && ((sizeof(DTypeKV_) == 2) || is_fp4_type_v<DTypeKV_>);'),
    ('AttentionVariant::use_softmax && is_fp4_type_v<DTypeKV> && (HEAD_DIM_VO / 16 > 16) &&',
     'AttentionVariant::use_softmax && ((sizeof(DTypeKV) == 2) || is_fp4_type_v<DTypeKV>) && (HEAD_DIM_VO / 16 > 16) &&'),
]


def rewrite(source):
    changed=source
    for before,after in EDITS:
        if changed.count(before)!=1:raise ValueError('Exact installed single-prefill VO-split guards required')
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(EDITS):inverse=inverse.replace(after,before,1)
    if inverse!=source:raise ValueError('Private BF16 VO-split source inverse failed')
    return changed
