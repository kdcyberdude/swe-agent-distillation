"""Bounded opt-in PLE capacity screen using the unchanged BF16 balanced worker."""
from pathlib import Path
import json
import os
import runpy
import sys


if __name__ == '__main__':
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    from small_sft_frozen_embeddings import binding

    with binding(torch, gemma, enabled=True) as state:
        runpy.run_path(str(Path(__file__).with_name('small_sft_bf16_balanced_run.py')), run_name='__main__')
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    (output / f"rank{os.environ['LOCAL_RANK']}.PLE-capacity.json").write_text(
        json.dumps(state, indent=2) + '\n')
