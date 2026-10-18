"""Close the original component gates for the shared-Q/native-PV candidate."""
from pathlib import Path


if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_gluon_shared_query_readout.py').read_text()
    for before, after in [
        ('small-sft70-gluon-shared-query-GPU-20261018-v1',
         'small-sft70-gluon-shared-native-PV-GPU-20261018-v1'),
        ('gluon-shared-query-GPU-v1', 'gluon-shared-native-PV-GPU-v1'),
        ('gluon_shared_query_GPU_closed_v1.json', 'gluon_shared_native_PV_GPU_closed_v1.json'),
    ]:
        assert source.count(before)==1
        source = source.replace(before, after, 1)
    exec(compile(source, __file__+':readout', 'exec'))
