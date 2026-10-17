"""Compare CUDA replay with the CURRENT packed/fused provider on retained input.

The older native oracle remains an accuracy control, not our speed baseline.
This probe adds matched current-provider timings to the unchanged numerical
and graph lifetime checks; it makes no whole-model performance claim.
"""
import argparse
import inspect
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

try:
    from . import large_sft_graph_forward_probe as parent
except ImportError:
    import large_sft_graph_forward_probe as parent


def variant_sources(variant):
    provider,identities = parent.variant_sources(variant)
    identities['files'][str(Path(__file__))] = parent.parent.numeric.sha(__file__)
    return provider,identities


def replay_checks(torch,core,q,k,v,incoming,selection,report):
    parent.replay_checks(torch,core,q,k,v,incoming,selection,report)
    window = 1024 if q.shape[-1] == 256 else None
    current = SimpleNamespace(forward=core.current_eager_forward,vjp=core.current_eager_vjp)
    def measure(name,call):
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        started = time.monotonic()
        value = call()
        torch.cuda.synchronize()
        elapsed = time.monotonic()-started
        del value
        return dict(seconds=elapsed,baseline_bytes=baseline,
                    peak_bytes=torch.cuda.max_memory_allocated())
    report['matched_current_provider_timings'] = parent.parent.warm_timings(
        dict(current=current,replay=core),q,k,v,incoming,window,2,measure)


if __name__ == '__main__':
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument('--physical-gpu',type=int,choices=(2,5),required=True)
    selected,remaining = selection.parse_known_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[selected.physical_gpu]
    sys.argv = [sys.argv[0],*remaining]
    raw = parent.parent
    namespace = {**vars(raw),'VARIANTS':('graph_forward',),
        'variant_sources':variant_sources,'_replay_checks':replay_checks}
    source = parent.graph.render_main(inspect.getsource(raw.main))
    assert source.count('12*2**30') == 2
    source = source.replace('12*2**30','16*2**30').replace('12 GiB GPU','16 GiB GPU')
    exec(compile(source,__file__+':main','exec'),namespace)
    namespace['main']()
