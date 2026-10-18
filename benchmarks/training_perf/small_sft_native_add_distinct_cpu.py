"""Check disjoint-operand bracket entries and source inversion before CUDA."""
from pathlib import Path


if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_compressed_pool_add_cpu.py').read_text()
    for kind in ('probe','run'):
        before = 'small_sft_compressed_pool_add_'+kind+'.py'
        assert source.count(before)==1
        source = source.replace(before,'small_sft_native_add_distinct_'+kind+'.py',1)
    exec(compile(source,__file__+':CPU','exec'))
