"""Operation candidate: recompute P instead of retaining64 FP32 registers.

Keep the native512-thread delta tree, represented scores/statistics and high
BF16 stores. Extra score reads/exp may outweigh reduced register pressure.
"""
from pathlib import Path

try:
    from . import large_sft_single_bf16_high_PDS as parent
except ImportError:
    import large_sft_single_bf16_high_PDS as parent


SEAMS=(
    ('    float probabilities[64];\n',''),
    ('                probabilities[4*tile+j]=p;\n',''),
    ('            Input gradients;\n',
     '            Input gradients,reloaded_scores;\n'
     '            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3},[%4];"\n'
     '                : "=f"(reloaded_scores.val[0]),"=f"(reloaded_scores.val[1]),\n'
     '                  "=f"(reloaded_scores.val[2]),"=f"(reloaded_scores.val[3])\n'
     '                : "l"(scores+base+column) : "memory");\n'),
    ('                const float p=probabilities[4*tile+j];',
     '                const float value=column+j<=limit ? reloaded_scores.val[j] : -CUDART_INF_F;\n'
     '                const float p=std::exp(value-maximum)/sum;'),
    ('namespace at::native::sft_persistent_pds {','namespace at::native::sft_recompute_pds {'),
    ('m.def("fused",&at::native::sft_persistent_pds::fused);',
     'm.def("fused",&at::native::sft_recompute_pds::fused);'),
)


def source():
    original=parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    # Empty deletions have no unique inverse seam; restore at their original
    # adjacent statements before checking the remaining substitutions.
    restored=changed.replace('    float accumulator[4]',
        '    float probabilities[64];\n    float accumulator[4]',1)
    restored=restored.replace('                accumulator[j]=accumulator[j]+__fmul_rn(p,gradients.val[j]);',
        '                probabilities[4*tile+j]=p;\n                accumulator[j]=accumulator[j]+__fmul_rn(p,gradients.val[j]);',1)
    for before,after in reversed(SEAMS[2:]):restored=restored.replace(after,before,1)
    assert restored==original,'Original reduction, masks, rounding and launch source inverse'
    return changed


def binding_source():
    original=parent.binding_source()
    before="name='sft_single_BF16_high_PDS'";after="name='sft_recompute_high_PDS'"
    assert original.count(before)==1
    return original.replace(before,after,1)


_scope={**vars(parent.parent),'SOURCE':source()}
exec(compile(binding_source(),__file__+':isolated_recompute_extension','exec'),_scope)


def bind(torch,build_directory):
    directory=Path(build_directory).with_name('recompute_high_PDS_build_v1')
    return _scope['bind'](torch,str(directory))
