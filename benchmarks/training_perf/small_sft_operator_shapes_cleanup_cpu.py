"""Six cleanup guard regressions and a read-only diagnostic-export plan."""
from pathlib import Path

if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_checkpoint_cleanup_cpu.py').read_text()
    for before,after in [('test_small_sft_checkpoint_cleanup.py','test_small_sft_operator_shapes_cleanup.py'),
                         ('small_sft_checkpoint_cleanup.py','small_sft_operator_shapes_cleanup.py')]:
        assert source.count(before)==1
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':CPU','exec'))
