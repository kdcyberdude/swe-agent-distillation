"""Full native global decoder bytes with the proven forward pack reuse.

Reuse the corrected complete native global control; preserve all original
represented inputs, output/gradient checks, production host cache and bounds.
No complete-model, performance, MFU or training-quality admission.
"""
import argparse
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_global_native_pack_layer as candidate
    from . import large_sft_pipeline_layer_probe as parent
    from . import large_sft_cached_probe_v2 as cached
except ImportError:
    import large_sft_global_native_pack_layer as candidate
    import large_sft_pipeline_layer_probe as parent
    import large_sft_cached_probe_v2 as cached


def run(plan,output):
    context=SimpleNamespace(**{**vars(parent.parent),'run':cached.run})
    selected=FunctionType(parent.run.__code__,{**vars(parent),'parent':context,'candidate':candidate},'run')
    selected(plan,output,'global')
    report=parent.parent.local.base.read(output/'result.json')
    report.update(schema='large_sft_global_native_pack_layer_bytes_v1',native_forward_parts_reused=True)
    parent.parent.local.base.write(output/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.parent.local.base.read(args.plan),args.output)
