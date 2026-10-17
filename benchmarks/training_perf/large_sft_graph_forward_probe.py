"""Retained real-input native forward/global VJP CUDA-graph qualification."""
import argparse
import inspect
import os
from pathlib import Path
import sys

try:
    from . import large_sft_graph_probe as graph
except ImportError:
    import large_sft_graph_probe as graph

parent = graph.parent


def variant_sources(variant):
    assert variant == 'graph_forward'
    provider = Path(__file__).with_name('large_sft_graph_forward.py')
    files = (Path(__file__),provider,Path(graph.__file__),
        provider.with_name('large_sft_graph_attention.py'),
        provider.with_name('test_large_sft_graph_forward.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Native query geometry/FP32 contractions/high-residual pack; per-KV forward/globalVJP CUDA replay. Original FP64/outlier/semantic gates unchanged.')


def replay_checks(torch,core,q,k,v,incoming,selection,report):
    window = 1024 if q.shape[-1] == 256 else None
    if window is None:
        graph.replay_checks(torch,core,q,k,v,incoming,selection,report)
    report['forward_CUDA_graph_stats'] = core.forward_graph_stats
    eager = core.current_eager_forward(q,k,v,window)
    actual = core.forward(q,k,v,window)
    report['current_forward_bits_equal'] = bool(torch.equal(eager,actual))
    del eager
    sample = parent.numeric.select_samples(actual,'Y',selection).clone()
    zero = core.forward(q,k,torch.zeros_like(v),window)
    report['natural_graph_zero_value_forward_pass'] = graph.all_zero((zero.transpose(1,2),))
    report['prior_forward_samples_survive_replay'] = bool(torch.equal(sample,parent.numeric.select_samples(actual,'Y',selection)))
    assert report['natural_graph_zero_value_forward_pass'] and report['prior_forward_samples_survive_replay']


if __name__ == '__main__':
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument('--physical-gpu',type=int,choices=(2,5),required=True)
    selected,remaining = selection.parse_known_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[selected.physical_gpu]
    sys.argv = [sys.argv[0],*remaining]
    namespace = {**vars(parent),'VARIANTS':('graph_forward',),
        'variant_sources':variant_sources,'_replay_checks':replay_checks}
    source = graph.render_main(inspect.getsource(parent.main))
    assert source.count('12*2**30') == 2
    source = source.replace('12*2**30','16*2**30').replace('12 GiB GPU','16 GiB GPU')
    exec(compile(source,__file__+':main','exec'),namespace)
    namespace['main']()
