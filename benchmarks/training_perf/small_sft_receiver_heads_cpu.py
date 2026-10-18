"""Run the existing isolated CPU harness for the receiver head-batch proof."""
from pathlib import Path


if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_dq_lt_pytest_cpu.py').read_text()
    edits = [
        ('test_small_sft_dq_lt.py','test_small_sft_receiver_heads.py'),
        ("int(suite.attrib['tests'])==7","int(suite.attrib['tests'])==5"),
        ('tests=7','tests=5'),
        ('Original seven dQ-only factory/ownership/native-compressed/head4-head1 and backend-restoration checks',
         'Five independent factory/closure/registry/native-compressed/source-preservation checks for receiver head4 with source head4 unchanged'),
    ]
    for before,after in edits:
        assert source.count(before)==1
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':CPU','exec'))
