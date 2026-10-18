"""Capture represented BF16 inputs from a real natural-context QAT forward pass."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors.torch import save_file

TARGETS = tuple(f'layers.{layer}.{name}' for layer, name in (
    (0, 'self_attn.qkv_proj'), (14, 'self_attn.qkv_proj'),
    (0, 'mlp.gate_up_proj'), (15, 'mlp.gate_up_proj'),
    (0, 'mlp.down_proj'), (15, 'mlp.down_proj')))
ATTENTION_TARGETS = tuple(f'layers.{layer}.self_attn.attn' for layer in (0, 14))
TENSOR_KEYS = TARGETS + tuple(f'{name}.{part}' for name in ATTENTION_TARGETS
                            for part in ('q', 'k', 'v', 'output'))
ROWS = 8192
CONFIG_SHA256 = 'd1b2018bd9bd9459ce40b2998c0e32ab7df693053520cfbcdcf47a93cd4410d7'
CHECKPOINT_SHA256 = '93177bfc1b53823f2e01c7cebc3b94f65d189e373a647d086112f614ba448ab9'


def select_prompt(path):
    selected = None
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['dataset'] == 'retrieval' and (selected is None or
                    len(row['prompt_token_ids']) > len(selected['prompt_token_ids'])):
                selected = {key: row[key] for key in ('dataset', 'index', 'prompt_token_ids')}
    if selected is None or not ROWS <= len(selected['prompt_token_ids']) < 32768:
        raise ValueError('Require an original natural long-context input within32K')
    return selected


def install_capture(model, attention_tokens=None):
    if attention_tokens is not None and (type(attention_tokens) is not int or not ROWS <= attention_tokens < 32768):
        raise ValueError('Require the actual natural prompt length within32K')
    modules = list(model.named_modules())
    selected = {}
    for suffix in TARGETS + ATTENTION_TARGETS:
        matches = [(name, module) for name, module in modules if name.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError('Missing or ambiguous native projection: ' + suffix)
        selected[suffix] = matches[0]
    state, handles, attention = {}, [], {}
    for suffix in TARGETS:
        name, module = selected[suffix]
        def receive(module, args, key=suffix):
            value = args[0]
            if key not in state and value.ndim == 2 and value.shape[0] == ROWS:
                if value.dtype != torch.bfloat16:
                    raise ValueError('Expected actual BF16 projection inputs')
                state[key] = value.detach().to(device='cpu', copy=True).contiguous()
        handles.append(module.register_forward_pre_hook(receive))
    for suffix in ATTENTION_TARGETS:
        name, module = selected[suffix]
        impl = module.impl
        attention[suffix] = dict(implementation=type(impl).__name__, num_heads=impl.num_heads,
            num_kv_heads=impl.num_kv_heads, head_size=impl.head_size, scale=impl.scale,
            sliding_window=list(impl.sliding_window), logits_soft_cap=impl.logits_soft_cap)
        if attention_tokens is not None:
            attention[suffix]['capture_tokens_requested'] = attention_tokens
        def receive_attention(module, args, key=suffix):
            count = args[0].shape[0]
            if attention_tokens is None:
                take = key + '.q' not in state and count == ROWS
            else:
                captured = sum(v.shape[0] for v in state.get(key + '.q', []))
                take = captured < attention_tokens
                if take and (not 0 < count <= ROWS or captured + count > attention_tokens):
                    raise ValueError('Attention chunks exceed the original prompt')
            if take:
                if len(args) != 3 or any(v is None or v.dtype != torch.bfloat16
                        or v.ndim != 2 or v.shape[0] != count for v in args):
                    raise ValueError('Require complete actual BF16 Q/K/V inputs')
                for part, value in zip(('q', 'k', 'v'), args, strict=True):
                    saved = value.detach().to(device='cpu', copy=True).contiguous()
                    if attention_tokens is None:
                        state[key + '.' + part] = saved
                    else:
                        state.setdefault(key + '.' + part, []).append(saved)
        def receive_attention_output(module, args, value, key=suffix):
            if attention_tokens is None:
                take = key + '.q' in state and key + '.output' not in state
            else:
                take = len(state.get(key + '.output', [])) < len(state.get(key + '.q', []))
            if take:
                if value.dtype != torch.bfloat16 or value.ndim != 2 or value.shape[0] != args[0].shape[0]:
                    raise ValueError('Require actual BF16 attention output')
                saved = value.detach().to(device='cpu', copy=True).contiguous()
                if attention_tokens is None:
                    state[key + '.output'] = saved
                else:
                    state.setdefault(key + '.output', []).append(saved)
        handles.append(module.register_forward_pre_hook(receive_attention))
        handles.append(module.register_forward_hook(receive_attention_output))
    model._qat_input_capture = state, handles, attention
    return {suffix: name for suffix, (name, _) in selected.items()}


def export_capture(model, directory):
    state, handles, attention = model._qat_input_capture
    if set(state) != set(TENSOR_KEYS):
        raise ValueError('Native forward did not capture every projection/attention tensor')
    for name, metadata in attention.items():
        expected = metadata.get('capture_tokens_requested')
        if expected is not None:
            for part in ('q', 'k', 'v', 'output'):
                key = name + '.' + part
                if sum(value.shape[0] for value in state[key]) != expected:
                    raise ValueError('Incomplete original attention prompt capture')
                state[key] = torch.cat(state[key])
    for handle in handles:
        handle.remove()
    output = Path(directory) / 'projection_inputs.safetensors'
    if output.exists():
        raise FileExistsError(output)
    save_file(state, output)
    result = {key: dict(shape=list(value.shape), dtype=str(value.dtype),
        sha256=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest())
        for key, value in state.items()}
    del model._qat_input_capture
    return dict(tensors=result, attention=attention)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class CaptureWorkerExtension:
    def install_qat_capture(self, attention_tokens=None):
        return install_capture(self.model_runner.get_model(), attention_tokens)

    def export_qat_capture(self, directory):
        return export_capture(self.model_runner.get_model(), directory)


def capture(model_dir, requests, requests_sha256, output, *, full_attention=False):
    # This entrypoint is for a separately leased single GPU, not a serving worker.
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0].startswith('GPU-'):
        raise ValueError('Require one explicitly allocated GPU UUID')
    if sha(requests) != requests_sha256:
        raise ValueError('Frozen natural prompt IDs changed')
    if (sha(model_dir / 'config.json') != CONFIG_SHA256
            or sha(model_dir / 'model.safetensors') != CHECKPOINT_SHA256):
        raise ValueError('Original QAT checkpoint changed')
    selected = select_prompt(requests)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'input.json').write_text(json.dumps(selected) + '\n')
    from vllm import LLM, SamplingParams
    llm = LLM(model=str(model_dir), dtype='bfloat16', seed=42, tensor_parallel_size=1,
        max_model_len=32768, max_num_seqs=1, max_num_batched_tokens=ROWS,
        language_model_only=True, enable_chunked_prefill=True, gpu_memory_utilization=.65,
        enforce_eager=True, skip_tokenizer_init=True, enable_prefix_caching=False,
        worker_extension_cls='capture.CaptureWorkerExtension')
    try:
        matches = llm.collective_rpc('install_qat_capture',
            args=(len(selected['prompt_token_ids']) if full_attention else None,))
        replies = llm.generate([dict(prompt_token_ids=selected['prompt_token_ids'])],
            SamplingParams(temperature=0., seed=42, max_tokens=1), use_tqdm=False)
        assert len(replies) == 1 and replies[0].prompt_token_ids == selected['prompt_token_ids']
        (output / 'model_call.json').write_text(json.dumps(dict(prompt_tokens=len(replies[0].prompt_token_ids),
            output_token_ids=replies[0].outputs[0].token_ids, finish_reason=replies[0].outputs[0].finish_reason,
            scope='One-token operation-input capture only; not a quality or throughput evaluation.')) + '\n')
        tensors = llm.collective_rpc('export_qat_capture', args=(str(output),))
        assert len(tensors) == 1
        (output / 'manifest.json').write_text(json.dumps(dict(matches=matches, **tensors[0],
            requests_sha256=requests_sha256, input_tokens=len(selected['prompt_token_ids']),
            tensor_file_sha256=sha(output / 'projection_inputs.safetensors'), GPU_UUID=visible[0],
            torch_version=torch.__version__, checkpoint_sha256=CHECKPOINT_SHA256,
            config_sha256=CONFIG_SHA256, checkpoint_quantization_dtype_preserved=True,
            eager_capture=True,
            attention_scope=('All consecutive chunks of the complete original natural prompt, starting at position0; '
                  if full_attention else 'First8192-token chunk of one fresh original natural prompt, starting at position0; ') +
                  'prefix caching disabled, no prior requests. Q/K/V are captured after native norm/RoPE. '
                  'Native attention output and exact scale/window/softcap metadata are retained.',
            scope='Actual native eager QAT projection and attention inputs/outputs captured after model initialization on one '
                  'unchanged natural long context. No dummy/padded inputs or verifier fields. '
                  'No numerical, quality or MFU qualification.'), indent=2) + '\n')
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('requests', type=Path)
    parser.add_argument('requests_sha256')
    parser.add_argument('output', type=Path)
    parser.add_argument('--full-attention', action='store_true')
    args = parser.parse_args()
    capture(args.model_dir, args.requests, args.requests_sha256, args.output, full_attention=args.full_attention)
