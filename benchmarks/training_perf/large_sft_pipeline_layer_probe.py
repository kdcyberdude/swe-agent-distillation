"""Production pipeline layer cache placement versus full native decoder bytes.

Local layers retain MLP values on GPU; global layers retain them on host, as
in the proposed fixed stage map. Reuse source/input-bound native references
when available. Require every Y/input/LoRA-gradient bit, zero native replay
forward calls, complete caches and statistics. No model or MFU admission.
"""
import argparse
from functools import partial
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fast_token_layer_probe as parent
    from . import large_sft_token_pipeline_layers as candidate
except ImportError:
    import large_sft_fast_token_layer_probe as parent
    import large_sft_token_pipeline_layers as candidate


def run(plan,output,kind):
    module=SimpleNamespace(**{**vars(parent.fast),
        'LocalLayer':partial(candidate.LocalLayer,GPU_MLP=True),
        'GlobalLayer':partial(candidate.GlobalLayer,GPU_MLP=False)})
    selected=FunctionType(parent.run.__code__,{**vars(parent),'fast':module,'__doc__':__doc__},'run')
    selected(plan,output,kind)
    report=parent.local.base.read(output/'result.json')
    cache=report['execution']['value_cache']
    assert (cache['GPU_MLP_capacity_bytes']>0)==(kind=='local')
    assert cache['closed'] and cache['puts']==cache['takes']==32
    report.update(schema='large_sft_pipeline_layer_bytes_v1',production_GPU_MLP_cache=kind=='local')
    parent.local.base.write(output/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--kind',choices=('local','global'),required=True)
    args=parser.parse_args();run(parent.local.base.read(args.plan),args.output,args.kind)
