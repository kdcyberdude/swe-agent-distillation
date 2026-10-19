"""Bounded CPU protocol/value proof before mirrored-primal GPU admission."""
from pathlib import Path

if __name__=='__main__':
    source=Path(__file__).with_name('small_sft_dq_lt_pytest_cpu.py').read_text()
    edits=[
        ('test_small_sft_dq_lt.py','test_small_sft_head_pair_mirror.py'),
        ("int(suite.attrib['tests'])==7","int(suite.attrib['tests'])==8"),
        ('tests=7','tests=8'),
        ('Original seven dQ-only factory/ownership/native-compressed/head4-head1 and backend-restoration checks',
         'Eight mirror protocol/value tests: all three fixed pairs with two epochs/strides/lengths, nativeY/LSE preservation and all gradients/HF head sums, delayed-credit ownership, sharedKV storage/version guards, LIFO epoch/exception cleanup, unchanged original VJP assembly'),
    ]
    for before,after in edits:
        assert source.count(before)==1,before
        source=source.replace(before,after,1)
    exec(compile(source,__file__+':CPU','exec'))
