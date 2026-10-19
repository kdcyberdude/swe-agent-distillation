"""Reuse unchanged actual-input FP64/semantic/timing gates for FlexAttention."""
from pathlib import Path
from types import FunctionType
import argparse
import os
import sys

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant == 'flex'
    provider = Path(__file__).with_name('large_sft_flex_attention.py')
    files = (Path(__file__),provider,Path(parent.__file__),
             provider.with_name('test_large_sft_flex_attention.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Fixed-tile Triton FlexAttention; same BF16 operands,scale1,causal/GQA and masked VJP; original oracle/outlier/zero gates.')


if __name__ == '__main__':
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument('--physical-gpu',type=int,choices=(2,5),required=True)
    selected, remaining = selection.parse_known_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[selected.physical_gpu]
    sys.argv = [sys.argv[0],*remaining]
    main = FunctionType(parent.main.__code__,{**vars(parent),
        'VARIANTS':('flex',),'variant_sources':variant_sources},'main')
    main()
