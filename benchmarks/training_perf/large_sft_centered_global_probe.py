"""Retained-input fixed FP64/semantic screen for centered global forward."""
import argparse
import inspect
import os
from pathlib import Path
import sys

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant == 'centered_global'
    provider = Path(__file__).with_name('large_sft_centered_global_attention.py')
    files = (Path(__file__),provider,provider.with_name('large_sft_centered_dual_forward.py'),
        provider.with_name('large_sft_dual_flash_forward.py'),provider.with_name('test_large_sft_centered_dual_forward.py'),
        provider.with_name('test_large_sft_centered_global_attention.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Natural-logit centered global online dual-BF16 forward; native local forward/currentVJPs; original fixed gates')


if __name__ == '__main__':
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument('--physical-gpu',type=int,choices=(2,5),required=True)
    selected,remaining = selection.parse_known_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[selected.physical_gpu]
    sys.argv = [sys.argv[0],*remaining]
    namespace = {**vars(parent),'VARIANTS':('centered_global',),'variant_sources':variant_sources}
    exec(compile(inspect.getsource(parent.main),__file__+':main','exec'),namespace)
    namespace['main']()
