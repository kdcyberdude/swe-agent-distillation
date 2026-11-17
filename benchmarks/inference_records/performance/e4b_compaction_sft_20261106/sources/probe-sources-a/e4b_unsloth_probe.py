import json
import os
from pathlib import Path
import time

started = time.monotonic()
out = Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106/unsloth-probe-a')
out.mkdir(exist_ok=False)
def emit(**fields):
    with (out / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(seconds=time.monotonic()-started, **fields)) + '\n')
    print(json.dumps(fields), flush=True)
emit(stage='importing', gpu=os.environ['CUDA_VISIBLE_DEVICES'])
from unsloth import FastModel
import torch
emit(stage='loading')
model, processor = FastModel.from_pretrained(
    model_name='/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct',
    max_seq_length=32768, load_in_4bit=True, dtype=torch.bfloat16,
    local_files_only=True, full_finetuning=False)
packed = [n for n,m in model.named_modules() if getattr(m, '_unsloth_int4_packed_linear', False)]
emit(stage='loaded', packed_modules=len(packed), allocated=torch.cuda.memory_allocated(),
     peak=torch.cuda.max_memory_allocated(), model_class=type(model).__name__)
assert packed, 'exact packed INT4 loader was not used'
assert not any(type(m).__name__ == 'Linear4bit' for m in model.modules()), 'NF4 substitution is not authorized'
(out / 'packed-modules.json').write_text(json.dumps(packed, indent=2))
