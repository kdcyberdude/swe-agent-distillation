"""Same exclusive two-architecture bracket with matched disjoint operands."""
from pathlib import Path


if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_native_add_cost_run.py').read_text()
    before = 'small_sft_native_add_cost_probe.py'
    assert source.count(before)==1
    source = source.replace(before,'small_sft_native_add_distinct_probe.py',1)
    exec(compile(source,__file__+':controller','exec'))
