"""Fresh canonical three-layer native proof for compressed-cache K/V rings.

Attempt0 checks every reused native Q/K/V output; attempt1 disables debug
recomputation and still requires all decoder/input/LoRA bytes after reset.
Use the original native control, not a retained unit-scale reference.
"""
import argparse
import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_checkpoint_scalar_probe as canonical
    from . import large_sft_KV_lookahead_stage_probe as original
    from . import large_sft_lossless_KV_stage as candidate
except ImportError:
    import large_sft_checkpoint_scalar_probe as canonical
    import large_sft_KV_lookahead_stage_probe as original
    import large_sft_lossless_KV_stage as candidate

_scope={**vars(original),'candidate':candidate}
exec(compile(inspect.getsource(original.TimedStage),__file__+':original_ring_timed_stage','exec'),_scope)
TimedStage=_scope['TimedStage']
_stage=SimpleNamespace(**{**vars(canonical.stage),'TimedStage':TimedStage})
_run=FunctionType(canonical.run.__code__,{**vars(canonical),'stage':_stage},'run')


def run(plan,output):
    _run(plan,output,'stage')
    base=canonical.pipeline.parent.local.base;report=base.read(output/'result.json')
    assert report['checkpoint_layer_scalars']['sha256']==plan['expected_checkpoint_layer_scalar_sha256']
    assert len(report['attempts'])==2
    for attempt in report['attempts']:
        for layer in attempt['execution']['layers']:
            proof=layer['native_QKV_lookahead'];cache=layer['value_cache']
            assert proof['base_debug_native_checks']==(93 if attempt['attempt']==0 else 0)
            assert proof['base_hits']==proof['base_captures']==93 and proof['fresh_base_outputs']==3
            assert proof['prepares']==proof['discarded_O_stubs']==31 and proof['extra_root_events_joined']
            assert proof['KV_ring_bytes']==2048*16*256*2*2
            assert cache['lossless_GPU_MLP']==(layer['index']==1)
            assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
            assert cache['MLP_codec_encodes']==cache['MLP_codec_decodes']==(32 if layer['index']==1 else 0)
    report.update(schema='large_sft_canonical_lossless_KV_stage_bytes_v1',canonical_ring_cache_scopes=6,
        model_integrated=False,scope=__doc__)
    base.write(output/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--kind',choices=('stage',),default='stage')
    args=parser.parse_args();run(canonical.pipeline.parent.local.base.read(args.plan),args.output)
