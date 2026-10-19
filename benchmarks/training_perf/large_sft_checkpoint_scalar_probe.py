"""Repeat native decoder/cache byte proofs using actual checkpoint scales.

Fresh full native controls only; old prototype controls used unit scales and
cannot be reused as canonical checkpoint evidence. No model/MFU admission.
"""
import argparse
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_checkpoint_scalars as canonical
    from . import large_sft_pipeline_layer_probe as pipeline
    from . import large_sft_cached_probe_v2 as cached
    from . import large_sft_token_stage_probe as stage
except ImportError:
    import large_sft_checkpoint_scalars as canonical
    import large_sft_pipeline_layer_probe as pipeline
    import large_sft_cached_probe_v2 as cached
    import large_sft_token_stage_probe as stage


def run(plan,output,kind):
    assert 'native_control_result' not in plan,'Unit-scale native controls are not checkpoint controls'
    try:
        from .large_sft_token_pipeline_diagnostics import verify_checkpoint
    except ImportError:
        from large_sft_token_pipeline_diagnostics import verify_checkpoint
    expected=canonical.parent.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    assert Path(plan['checkpoint_identity']['path']).resolve()==expected.resolve()
    verify_checkpoint(plan['checkpoint_identity'])
    local=SimpleNamespace(**{**vars(pipeline.parent.local),'_verify_checkpoint_scalars':canonical.verify})
    if kind=='stage':
        selected=FunctionType(stage.run.__code__,{**vars(stage),'parent':local,'compile':canonical.probe_compile},'run')
        selected(plan,output)
    else:
        context=SimpleNamespace(**{**vars(pipeline.parent),'local':local,'run':cached.run,'compile':canonical.probe_compile})
        selected=FunctionType(pipeline.run.__code__,{**vars(pipeline),'parent':context},'run')
        selected(plan,output,kind)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--kind',choices=('local','global','stage'),required=True)
    args=parser.parse_args();run(pipeline.parent.local.base.read(args.plan),args.output,args.kind)
