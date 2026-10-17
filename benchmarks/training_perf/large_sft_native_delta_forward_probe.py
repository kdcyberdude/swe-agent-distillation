"""Combined native fusions with full current-provider gradient byte comparison."""
import argparse
import inspect
import os
from pathlib import Path
import sys

try:
    from . import large_sft_native_softmax_forward_probe as shared
except ImportError:
    import large_sft_native_softmax_forward_probe as shared

parent = shared.parent


def variant_sources(variant):
    assert variant == 'native_delta'
    provider = Path(__file__).with_name('large_sft_native_delta_attention.py')
    files = (Path(__file__),provider,provider.with_name('large_sft_native_delta.py'),
        provider.with_name('large_sft_native_pack_fusion_attention.py'),provider.with_name('test_large_sft_native_delta_attention.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Native forwardpacking+nativeglobaldelta; fullY/currentgradientbytes required')


def gradient_bytes(torch,gradients,q,k,v,go,window,report):
    current = shared.current.create(torch,enabled=True)
    control = current.vjp(q,k,v,go,window)
    report['full_gradient_bytes_equal_current'] = [bool(torch.equal(a.view(torch.int16),b.view(torch.int16)))
        for a,b in zip(gradients,control)]
    assert all(report['full_gradient_bytes_equal_current'])


def render(source):
    before = "            samples.update({n:numeric.select_samples(x,n,selection).clone() for n,x in zip(('gQ','gK','gV'),gradients)})"
    after = "            if label == 'candidate':_gradient_bytes(torch,gradients,q,k,v,go,window,report)\n"+before
    assert source.count(before) == 1
    return source.replace(before,after,1)


if __name__ == '__main__':
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument('--physical-gpu',type=int,choices=(2,5),required=True)
    selected,remaining = selection.parse_known_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[selected.physical_gpu]
    sys.argv = [sys.argv[0],*remaining]
    namespace = {**vars(parent),'VARIANTS':('native_delta',),'variant_sources':variant_sources,
        'warm_timings':shared.matched_timings,'_gradient_bytes':gradient_bytes}
    exec(compile(render(inspect.getsource(parent.main)),__file__+':main','exec'),namespace)
    namespace['main']()
