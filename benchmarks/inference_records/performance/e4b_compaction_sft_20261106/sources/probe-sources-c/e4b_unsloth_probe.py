import json
import os
from pathlib import Path
import time

started = time.monotonic()
out = Path(os.environ['E4B_PROBE_OUTPUT'])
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
if os.environ.get('E4B_PROBE_TRAIN'):
    model = FastModel.get_peft_model(model, r=32, lora_alpha=64, lora_dropout=0., bias='none',
        target_modules=r'model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)',
        finetune_vision_layers=False, finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=False, use_gradient_checkpointing='unsloth', random_state=3407,
        temporary_location=str(out/'offload'))
    parameters = [p for p in model.parameters() if p.requires_grad]
    emit(stage='adapters', trainable=sum(p.numel() for p in parameters))
    tokenizer = getattr(processor, 'tokenizer', processor)
    text = tokenizer.apply_chat_template([dict(role='user', content='Explain a regression test.'),
        dict(role='assistant', content='A regression test detects a previously fixed failure.')],
        tokenize=True, enable_thinking=True)
    for length in (2048, 32768):
        # Capacity/gradient fixture only; repeated synthetic tokens do not establish useful32K throughput.
        ids = (text * ((length+len(text)-1)//len(text)))[:length]
        input_ids = torch.tensor([ids], device='cuda')
        model.train()
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        step_started = time.monotonic()
        logits = model(input_ids=input_ids[:, :-1], logits_to_keep=32, use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                                 input_ids[:, -32:].reshape(-1))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, float('inf'), error_if_nonfinite=True)
        torch.cuda.synchronize()
        emit(stage='backward', length=length, loss=float(loss.detach()), norm=float(norm),
             elapsed=time.monotonic()-step_started, peak=torch.cuda.max_memory_allocated())
        assert norm > 0 and torch.isfinite(norm)
