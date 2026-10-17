"""Full actual global forward bytes, fixed FP64 and semantic checks."""
import argparse
import inspect
import os
from pathlib import Path
import sys

try:
    from . import large_sft_capture_oracle_probe as parent
    from . import large_sft_fused_local_vjp as current
except ImportError:
    import large_sft_capture_oracle_probe as parent
    import large_sft_fused_local_vjp as current


def variant_sources(variant):
    assert variant == 'native_softmax'
    provider = Path(__file__).with_name('large_sft_native_softmax_attention.py')
    files = (Path(__file__),provider,provider.with_name('large_sft_native_softmax_pack.py'),
        provider.with_name('test_large_sft_native_softmax_attention.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Native large-row mask/softmax/dualpack fusion, sameGEMMs/localforward/currentVJPs; fullFWbytes required')


def matched_timings(backends,*args):
    import torch
    return parent.warm_timings({**backends,'current':current.create(torch,enabled=True)},*args)


if __name__ == '__main__':
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument('--physical-gpu',type=int,choices=(2,5),required=True)
    selected,remaining = selection.parse_known_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[selected.physical_gpu]
    sys.argv = [sys.argv[0],*remaining]
    namespace = {**vars(parent),'VARIANTS':('native_softmax',),'variant_sources':variant_sources,
        'warm_timings':matched_timings}
    exec(compile(inspect.getsource(parent.main),__file__+':main','exec'),namespace)
    namespace['main']()
