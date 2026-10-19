"""Operation candidate: one rounded reciprocal for each P/dS row.

Keep native exp, masks, the512-thread delta tree and BF16 high stores. Replacing
each division with a rounded reciprocal and multiplication changes FP32
rounding; actual-input FP64/outlier and paired cost gates remain required.
"""
from pathlib import Path

try:
    from . import large_sft_single_bf16_high_PDS as parent
except ImportError:
    import large_sft_single_bf16_high_PDS as parent

SEAMS=(
    ('    const float maximum=statistics[2*row],sum=statistics[2*row+1];',
     '    const float maximum=statistics[2*row],sum=statistics[2*row+1];\n'
     '    const float inverse=__frcp_rn(sum);'),
    ('                const float p=std::exp(value-maximum)/sum;',
     '                const float p=__fmul_rn(std::exp(value-maximum),inverse);'),
    ('namespace at::native::sft_persistent_pds {','namespace at::native::sft_reciprocal_pds {'),
    ('m.def("fused",&at::native::sft_persistent_pds::fused);',
     'm.def("fused",&at::native::sft_reciprocal_pds::fused);'),
)


def source():
    original=parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(SEAMS):restored=restored.replace(after,before,1)
    assert restored==original,'Only probability division and isolated namespace may change'
    return changed


def binding_source():
    original=parent.binding_source();before="name='sft_single_BF16_high_PDS'";after="name='sft_reciprocal_high_PDS'"
    assert original.count(before)==1
    return original.replace(before,after,1)


_scope={**vars(parent.parent),'SOURCE':source()}
exec(compile(binding_source(),__file__+':isolated_reciprocal_extension','exec'),_scope)


def bind(torch,build_directory):
    directory=Path(build_directory).with_name('reciprocal_high_PDS_build_v1')
    return _scope['bind'](torch,str(directory))
