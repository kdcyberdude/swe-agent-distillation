"""Bounded CPU source/ABI proof before the isolated full-dP GPU screen."""
from pathlib import Path

if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_dq_lt_pytest_cpu.py').read_text()
    edits = [
        ('test_small_sft_dq_lt.py','test_small_sft_full_dp.py'),
        ("int(suite.attrib['tests'])==7","int(suite.attrib['tests'])==8"),
        ('tests=7','tests=8'),
        ('Original seven dQ-only factory/ownership/native-compressed/head4-head1 and backend-restoration checks',
         'Eight actual factory/registry/closure, full-product BF16/F32 cuBLAS ABI and stride, immutable schedule/other-product and isolated-scope checks'),
    ]
    for before,after in edits:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':CPU','exec'))
