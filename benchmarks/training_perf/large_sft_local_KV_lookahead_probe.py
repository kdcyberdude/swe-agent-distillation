"""Native local decoder bytes with root/QKV lookahead and two-block K/V.

Use GPU MLP records and a source/input-bound retained full native decoder
control. Check all93reused frozen Q/K/V outputs against fresh native calls,
then all32decoder outputs/input gradients and4LoRA gradients. Debug checks
duplicate native work, so this is neither timing nor full-stage capacity.
"""
import argparse
from functools import partial
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fast_token_layer_probe as parent
    from . import large_sft_local_KV_lookahead as candidate
except ImportError:
    import large_sft_fast_token_layer_probe as parent
    import large_sft_local_KV_lookahead as candidate


def run(plan,output):
    module=SimpleNamespace(**{**vars(parent.fast),
        'LocalLayer':partial(candidate.Layer,GPU_MLP=True,verify_native_base=True)})
    selected=FunctionType(parent.run.__code__,{**vars(parent),'fast':module,'__doc__':__doc__},'run')
    selected(plan,output,'local')
    report=parent.local.base.read(output/'result.json')
    proof=report['execution']['native_QKV_lookahead']
    assert proof['base_debug_native_checks']==proof['base_hits']==proof['base_captures']==93
    assert proof['KV_ring_bytes']==2048*16*256*2*2
    report.update(schema='large_sft_local_KV_lookahead_decoder_bytes_v1',full_stage_capacity_qualified=False)
    parent.local.base.write(output/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.local.base.read(args.plan),args.output)
