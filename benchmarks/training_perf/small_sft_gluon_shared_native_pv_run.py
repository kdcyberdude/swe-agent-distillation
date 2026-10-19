"""Reuse the exclusive six-board lease and sequential physical0/2 bracket."""
from pathlib import Path


if __name__ == '__main__':
    source = Path(__file__).with_name('small_sft_gluon_shared_query_run.py').read_text()
    before = 'small_sft_gluon_shared_query_probe.py'
    assert source.count(before)==1
    source = source.replace(before, 'small_sft_gluon_shared_native_pv_probe.py', 1)
    exec(compile(source, __file__+':controller', 'exec'))
