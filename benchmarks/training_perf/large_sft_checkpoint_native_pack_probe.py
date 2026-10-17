"""Fresh canonical-checkpoint global decoder proof for native pack reuse."""
import argparse
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_checkpoint_scalar_probe as canonical
    from . import large_sft_global_native_pack_layer as native_pack
except ImportError:
    import large_sft_checkpoint_scalar_probe as canonical
    import large_sft_global_native_pack_layer as native_pack


_pipeline=SimpleNamespace(**{**vars(canonical.pipeline),'candidate':native_pack})
_run=FunctionType(canonical.run.__code__,{**vars(canonical),'pipeline':_pipeline},'run')


def run(plan,output):
    _run(plan,output,'global')
    base=canonical.pipeline.parent.local.base
    report=base.read(output/'result.json')
    assert report['checkpoint_layer_scalars']['sha256']==plan['expected_checkpoint_layer_scalar_sha256']
    report.update(schema='large_sft_checkpoint_native_pack_decoder_bytes_v1',native_forward_parts_reused=True)
    base.write(output/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(canonical.pipeline.parent.local.base.read(args.plan),args.output)
