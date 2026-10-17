"""Canonical three-decoder byte proof with compressed device MLP caches.

Use the original fresh native control, inputs, nonzero operation LoRA B,
two complete forward/reverse passes and reset. Storage is the only change.
"""
import argparse
import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_checkpoint_scalar_probe as canonical
    from . import large_sft_lossless_MLP_stage as stage
except ImportError:
    import large_sft_checkpoint_scalar_probe as canonical
    import large_sft_lossless_MLP_stage as stage

_scope={**vars(canonical.stage),'stage':SimpleNamespace(Stage=stage.Stage)}
exec(compile(inspect.getsource(canonical.stage.TimedStage),__file__+':original_timed_stage','exec'),_scope)
TimedStage=_scope['TimedStage']
_stage=SimpleNamespace(**{**vars(canonical.stage),'TimedStage':TimedStage})
_run=FunctionType(canonical.run.__code__,{**vars(canonical),'stage':_stage},'run')


def run(plan,output):
    _run(plan,output,'stage')
    base=canonical.pipeline.parent.local.base
    report=base.read(output/'result.json')
    assert report['checkpoint_layer_scalars']['sha256']==plan['expected_checkpoint_layer_scalar_sha256']
    assert len(report['attempts'])==2
    for attempt in report['attempts']:
        layers=attempt['execution']['layers'];assert [layer['index'] for layer in layers]==[0,1,2]
        for layer in layers:
            cache=layer['value_cache']
            assert cache['lossless_GPU_MLP'] and cache['raw_host_BF16'] and not cache['raw_BF16']
            assert cache['MLP_codec_encodes']==cache['MLP_codec_decodes']==32
            assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
            assert cache['closed'] and 0<cache['peak_GPU_MLP_encoded_bytes']<=32212*48384*2*1.015625
    report.update(schema='large_sft_lossless_MLP_canonical_stage_bytes_v1',
        compressed_device_MLP_cache_scopes=6,model_integrated=False,scope=__doc__)
    base.write(output/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--kind',choices=('stage',),default='stage')
    args=parser.parse_args();run(canonical.pipeline.parent.local.base.read(args.plan),args.output)
