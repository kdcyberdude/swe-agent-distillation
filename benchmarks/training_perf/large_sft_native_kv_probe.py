"""Full current-gradient bytes and fixed oracle for the restricted KV epilogue."""
import argparse
import inspect
import os
from pathlib import Path
import sys

try:
    from . import large_sft_native_delta_forward_probe as shared
except ImportError:
    import large_sft_native_delta_forward_probe as shared

parent = shared.parent


def variant_sources(variant):
    assert variant == 'native_kv'
    provider = Path(__file__).with_name('large_sft_native_kv_attention.py')
    files = (Path(__file__),provider,provider.with_name('large_sft_native_kv_product.py'),
        provider.with_name('large_sft_native_dual_product.py'),provider.with_name('test_large_sft_native_kv_product.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='OnlylargeglobalKVtransposedK2048 nativebeta1products, FP32/fullgradientbytes required')


if __name__ == '__main__':
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument('--physical-gpu',type=int,choices=(2,5),required=True)
    selected,remaining = selection.parse_known_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[selected.physical_gpu]
    sys.argv = [sys.argv[0],*remaining]
    namespace = {**vars(parent),'VARIANTS':('native_kv',),'variant_sources':variant_sources,
        'warm_timings':shared.shared.matched_timings,'_gradient_bytes':shared.gradient_bytes}
    exec(compile(shared.render(inspect.getsource(parent.main)),__file__+':main','exec'),namespace)
    namespace['main']()
