"""Reuse unchanged full-dP arithmetic proofs; test only the new allocation."""
from pathlib import Path

if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_dq_lt_pytest_cpu.py').read_text()
    edits = [
        ('test_small_sft_dq_lt.py','test_small_sft_full_dp_compressed.py'),
        ("int(suite.attrib['tests'])==7","int(suite.attrib['tests'])==3"),
        ('tests=7','tests=3'),
        ('Original seven dQ-only factory/ownership/native-compressed/head4-head1 and backend-restoration checks',
         'Three actual two-architecture allocation-only source/arena/registry/math-identity and required-owned-storage checks; prior eight full-dP arithmetic/ABI proofs reused unchanged'),
    ]
    for before,after in edits:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':CPU','exec'))
