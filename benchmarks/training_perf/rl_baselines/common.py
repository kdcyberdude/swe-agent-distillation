"""Shared real-document GRPO inputs and explicitly estimated useful FLOPs."""
import hashlib
import json
import re
from pathlib import Path

CONTEXT = 32768
COMPLETION = 1024
PROMPT = CONTEXT - COMPLETION - 256
RANK = 32
GROUP = 2
SECONDS = 900
INSTRUCTION = (
    'Read the document and answer the multiple-choice question. Give a brief '
    'explanation using document evidence, then finish with a separate line '
    'exactly "Answer: X", where X is A, B, C, or D.\n\nDocument:\n'
)
ANSWER = re.compile(r'(?im)^\s*(?:final\s+)?answer\s*:\s*([ABCD])\b')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def reward(completions, answer, **kwargs):
    """Same correctness and format reward for every checkpoint; no label in prompt."""
    values = []
    for completion, expected in zip(completions, answer, strict=True):
        text = completion if isinstance(completion, str) else completion[-1]['content']
        matches = ANSWER.findall(text)
        values.append(float(bool(matches) and matches[-1] == expected) + .1 * bool(matches))
    return values


def pack(row, tokenizer):
    document = tokenizer.encode(row['context'], add_special_tokens=False)
    suffix = '\n\nQuestion: ' + row['question'] + '\n' + '\n'.join(
        letter + '. ' + row['choice_' + letter] for letter in 'ABCD')

    def render(keep):
        if keep == len(document):
            text = row['context']
        else:
            front = (keep + 1) // 2
            text = (tokenizer.decode(document[:front])
                    + '\n[Middle omitted to fit the context window.]\n'
                    + tokenizer.decode(document[-(keep - front):]))
        content = INSTRUCTION + text + suffix
        messages = [{'role': 'user', 'content': content}]
        # Gemma's multimodal template accepts text blocks; no images are supplied.
        try:
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except (TypeError, ValueError):
            messages[0]['content'] = [{'type': 'text', 'text': content}]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return rendered, tokenizer.encode(rendered, add_special_tokens=False)

    low, high, best = 2, min(len(document), PROMPT), None
    while low <= high:
        keep = (low + high) // 2
        text, ids = render(keep)
        if len(ids) <= PROMPT:
            best = text, ids, keep
            low = keep + 1
        else:
            high = keep - 1
    if best is None or len(best[1]) < 30720:
        raise ValueError('Document does not supply a real near-32K prompt: ' + row['_id'])
    text, ids, keep = best
    audit = dict(id=row['_id'], prompt_tokens=len(ids), original_document_tokens=len(document),
                 retained_document_tokens=keep, padding_tokens=0, combined_cap=CONTEXT,
                 rendered_sha256=hashlib.sha256(text.encode()).hexdigest())
    return dict(prompt=text, answer=row['answer'], original_id=row['_id']), ids, audit


def geometry(config):
    """Architecture estimate, excluding embeddings, frozen weight gradients and recompute.

    This is not a hardware FLOP counter. MoE uses selected experts, never total
    expert parameters. Shared-KV layers omit their absent K/V projections.
    """
    config = config.get('text_config', config)
    hidden = config['hidden_size']
    heads = config['num_attention_heads']
    kv_heads = config['num_key_value_heads']
    intermediate = config['intermediate_size']
    layers = config['num_hidden_layers']
    types = config.get('layer_types', ['full_attention'] * layers)
    shared = config.get('num_kv_shared_layers', 0) or 0
    head_dim = config.get('head_dim', hidden // heads)
    global_dim = config.get('global_head_dim', head_dim)
    experts = config.get('num_experts_per_tok', 1) or 1
    mlp_params = 3 * hidden * intermediate * experts
    if config.get('model_type') == 'gpt_oss':
        mlp_params += hidden * config['num_local_experts']
    rows = []
    for i, kind in enumerate(types):
        dim = global_dim if kind == 'full_attention' else head_dim
        layer_kv_heads = (config.get('num_global_key_value_heads') or kv_heads) if kind == 'full_attention' else kv_heads
        projections = 2 * hidden * heads * dim
        if i < layers - shared:
            projections += (1 if config.get('attention_k_eq_v') and kind == 'full_attention' else 2) * hidden * layer_kv_heads * dim
        layer_mlp = mlp_params * (2 if config.get('use_double_wide_mlp') and i >= layers-shared else 1)
        layer_input = (3 * hidden * config.get('hidden_size_per_layer_input', 0))
        rows.append(dict(linear_parameters=projections + layer_mlp + layer_input, heads=heads, dim=dim,
                         window=config.get('sliding_window') if kind == 'sliding_attention' else None))
    return dict(layers=rows, head_parameters=hidden * config['vocab_size'])


def forward_flops(shape, tokens, *, prefix=0, head_tokens=None):
    """Causal prefill or cache-backed decode, using actual unpadded token lengths."""
    total = 0
    for layer in shape['layers']:
        window = layer['window']
        if window is None:
            pairs = tokens * prefix + tokens * (tokens + 1) // 2
        else:
            # Sum min(window, prefix + query_position + 1) without a long loop.
            ramp = max(0, min(tokens, window - prefix))
            pairs = ramp * prefix + ramp * (ramp + 1) // 2 + (tokens - ramp) * window
        total += 2 * layer['linear_parameters'] * tokens + 4 * layer['heads'] * layer['dim'] * pairs
    total += 2 * shape['head_parameters'] * (tokens if head_tokens is None else head_tokens)
    return total


def learner_flops(shape, prompt, completion, lora_parameters):
    # Base forward and input-gradient VJP; attention backward costs twice its
    # forward. Frozen base weight-gradient matmuls and recompute receive no credit.
    tokens = prompt + completion
    forward = forward_flops(shape, tokens, head_tokens=completion)
    linear = 2 * sum(x['linear_parameters'] for x in shape['layers']) * tokens
    head = 2 * shape['head_parameters'] * completion
    attention = forward - linear - head
    return 2 * (linear + head) + 3 * attention + 6 * lora_parameters * tokens
