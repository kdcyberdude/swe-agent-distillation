"""Fixed local oracle and full current-gradient bytes for the16warp launch."""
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
    assert variant == 'local_warps'
    provider = Path(__file__).with_name('large_sft_local_warps_attention.py')
    files = (Path(__file__),provider,provider.with_name('test_large_sft_local_warps_attention.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Only local numwarps8to16, originalM16N32/FP32stats/dualBF16/descendingKV order unchanged')


if __name__ == '__main__':
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument('--physical-gpu',type=int,choices=(2,5),required=True)
    selected,remaining = selection.parse_known_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[selected.physical_gpu]
    sys.argv = [sys.argv[0],*remaining]
    namespace = {**vars(parent),'VARIANTS':('local_warps',),'variant_sources':variant_sources,
        'warm_timings':shared.shared.matched_timings,'_gradient_bytes':shared.gradient_bytes}
    exec(compile(shared.render(inspect.getsource(parent.main)),__file__+':main','exec'),namespace)
    namespace['main']()
