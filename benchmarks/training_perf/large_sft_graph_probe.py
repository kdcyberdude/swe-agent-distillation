"""Actual-input FP64/semantic gates for independent-KV global CUDA replay."""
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
    assert variant == 'graph'
    provider = Path(__file__).with_name('large_sft_graph_attention.py')
    files = (Path(__file__),provider,Path(parent.__file__),
             provider.with_name('test_large_sft_graph_attention.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Original global query256 VJP; independent KV CUDA replay with private contiguous operands; native forward/local VJP. Unchanged numerical/semantic gates.')


def replay_checks(torch,core,q,k,v,incoming,selection,report):
    report['CUDA_graph_stats'] = core.graph_stats
    eager = core.current_eager_vjp(q,k,v,incoming,None)
    replayed = core.vjp(q,k,v,incoming,None)
    report['current_query256_bit_comparison'] = [bool(torch.equal(a,b)) for a,b in zip(eager,replayed)]
    del eager
    samples = [parent.numeric.select_samples(x,n,selection).clone() for x,n in zip(replayed,('gQ','gK','gV'))]
    zeros = core.vjp(q,k,v,torch.zeros_like(incoming),None)
    report['natural_graph_zero_incoming_pass'] = all_zero(zeros)
    report['prior_caller_gradient_samples_survive_replay'] = all(bool(torch.equal(a,parent.numeric.select_samples(x,n,selection)))
        for a,x,n in zip(samples,replayed,('gQ','gK','gV')))
    report['CUDA_graph_stats'] = core.graph_stats
    assert report['natural_graph_zero_incoming_pass'] and report['prior_caller_gradient_samples_survive_replay']


def all_zero(values):
    # count_nonzero on a full strided natural32K tensor materializes a multi-GiB
    # integer temporary. Bound that diagnostic allocation to one256-row tile.
    return all(not bool(value[:,:,start:start+256].count_nonzero())
        for value in values for start in range(0,value.shape[2],256))


def render_main(source):
    before = "        report['GPU_calls']=1;report['peak_GPU_reserved_bytes']=torch.cuda.max_memory_reserved()\n"
    after = "        _replay_checks(torch,candidate,q,k,v,go,selection,report)\n"+before
    assert source.count(before) == 1
    changed = source.replace(before,after,1)
    assert changed.replace(after,before,1) == source
    return changed


if __name__ == '__main__':
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument('--physical-gpu',type=int,choices=(2,5),required=True)
    selected,remaining = selection.parse_known_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[selected.physical_gpu]
    sys.argv = [sys.argv[0],*remaining]
    namespace = {**vars(parent),'VARIANTS':('graph',),'variant_sources':variant_sources,
                 '_replay_checks':replay_checks}
    exec(compile(render_main(inspect.getsource(parent.main)),__file__+':main','exec'),namespace)
    namespace['main']()
