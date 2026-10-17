"""Bounded paired-MLP pilot with byte-screened single-pass global P/dS."""
from contextlib import contextmanager
import inspect
import linecache
import os
from types import FunctionType

try:
    from . import large_sft_paired_mlp_run as parent
    from . import large_sft_persistent_score_delta as kernel
except ImportError:
    import large_sft_paired_mlp_run as parent
    import large_sft_persistent_score_delta as kernel

base = parent.base
attention = parent.parent.attention


def source():
    original = inspect.getsource(attention.compute)
    seams = [
        ("    backend = fused.bind(torch,str(forward.ARTIFACTS/'score_delta_pack_build_v1'))\n",
         "    backend = _persistent.bind(torch,str(forward.ARTIFACTS/'persistent_PDS_build_v2'))\n"),
        ('        reduced = backend.delta(scores,dp,statistics,start,length)\n'
         '        result = backend.pack(scores,dp,statistics,reduced,start,length,False)[:4]\n',
         '        reduced,*packed = backend.fused(scores,dp,statistics,start,length,False)\n'
         '        result = tuple(packed[:4])\n'),
    ]
    changed = original
    for before,after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(seams):inverse = inverse.replace(after,before,1)
    assert inverse == original, 'All native GEMMs, peer fallbacks and warm byte checks preserved'
    return changed


@contextmanager
def scoped_compute():
    original = attention.compute
    rendered = source()
    filename = __file__+':two_seam_inverse'
    linecache.cache[filename] = (len(rendered),None,rendered.splitlines(True),filename)
    namespace = {**vars(attention),'_persistent':kernel}
    exec(compile(rendered,filename,'exec'),namespace)
    replacement = namespace['compute']
    attention.compute = replacement
    try:yield
    finally:
        assert attention.compute is replacement
        attention.compute = original


def rank_main(plan,output):
    with scoped_compute():return parent.rank_main(plan,output)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['persistent_PDS_original_native_reduce_tree'] is True
    record = plan['persistent_PDS_operation_admission']
    assert base.sha(record['path']) == record['sha256']
    admission = base.read(record['path'])
    assert admission['admitted'] and admission['all68_native_bytes_and_FP64_cases_passed']
    assert min(admission['minimum_pipeline_speedup_by_card'].values()) > 1.2
    source_path = os.path.abspath(kernel.__file__)
    assert admission['source_sha256'][source_path] == plan['source_sha256'][source_path] == base.sha(source_path)
    for row in admission['records']:
        for field in ('result','receipt'):
            assert base.sha(row[field]['path']) == row[field]['sha256']
        receipt = base.read(row['receipt']['path'])
        assert receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['reason'] == 'completed'
    return plan


if __name__ == '__main__':
    group2 = parent.mlp.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
