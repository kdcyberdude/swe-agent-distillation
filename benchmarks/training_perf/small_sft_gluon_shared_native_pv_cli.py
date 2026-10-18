"""Check the native-PV probe and inherited controller parsers without CUDA."""
from pathlib import Path


if __name__ == '__main__':
    source = Path(__file__).with_name('small_sft_gluon_shared_query_cli.py').read_text()
    for name in ('probe', 'run'):
        before = 'small_sft_gluon_shared_query_'+name+'.py'
        assert source.count(before)==1
        source = source.replace(before, 'small_sft_gluon_shared_native_pv_'+name+'.py', 1)
    exec(compile(source, __file__+':CLI', 'exec'))
