"""The matched natural-32K QAT SFT measurement contract; CPU-only helpers."""
import hashlib
import json
import math
from pathlib import Path

INITIAL_SHA = '048a222b1920eb22a0d468baff7555a61acd1a46b67aba97bf82df6ef4dad5f8'
LENGTHS = [32140, 32101, 32212, 32142, 32078, 32157]
PEAKS = [209.5, 209.5, 165.2, 165.2, 165.2, 209.5]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def fixture(path):
    value = json.loads(Path(path).read_text())
    rows = value['examples']
    if value['context_cap'] != 32768 or [len(r['input_ids']) for r in rows] != LENGTHS:
        raise ValueError('The six natural documents must retain their actual near-32K lengths')
    if sum(len(r['input_ids'])-r['loss_start'] for r in rows) != value['global_target_tokens']:
        raise ValueError('Response supervision or global token denominator changed')
    if value['global_target_tokens'] != 2027:
        raise ValueError('Expected the retained 2027 response tokens')
    for row in rows:
        if not 0 < row['loss_start'] < len(row['input_ids']) <= 32768:
            raise ValueError('Invalid response mask')
    return value


def adapter_initial(torch, config):
    """Replay the unchanged factory-v1 CPU initializer and native module order."""
    generator = torch.Generator(device='cpu').manual_seed(7)
    result = {}
    for layer, kind in enumerate(config['layer_types']):
        dim = config['head_dim'] if kind == 'sliding_attention' else config['global_head_dim']
        shapes = [('q_proj', config['num_attention_heads']*dim)]
        if kind == 'sliding_attention' or not config['attention_k_eq_v']:
            shapes.append(('v_proj', config['num_key_value_heads']*dim))
        for projection, outputs in shapes:
            stem = f'layers.{layer}.self_attn.{projection}'
            a = torch.empty((32, config['hidden_size']), dtype=torch.float32)
            torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
            result[stem+'.lora_A'] = a.to(torch.bfloat16)
            result[stem+'.lora_B'] = torch.zeros((outputs, 32), dtype=torch.bfloat16)
    if len(result) != 220 or sum(t.numel() for t in result.values()) != 43827200:
        raise ValueError('Original rank32 q/v adapter topology changed')
    if adapter_digest(result.values()) != INITIAL_SHA:
        raise ValueError('CPU initialization differs from the retained native initializer')
    return result


def adapter_digest(values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.detach().cpu().contiguous().view(__import__('torch').uint8).numpy().tobytes())
    return digest.hexdigest()


def useful(config, shapes, tokens, targets):
    """Same useful-matrix convention as baseline32k-large-useful-work-v1."""
    frozen = lora = attention = 0
    for stem, (outputs, inputs) in shapes.items():
        layer = int(stem.split('layers.')[1].split('.')[0])
        first = layer == 0 and stem.endswith(('q_proj', 'k_proj', 'v_proj'))
        frozen += 2*tokens*outputs*inputs*(1 if first else 2)
        if stem.endswith(('q_proj', 'v_proj')):
            lora += 2*tokens*inputs*32*(2 if layer == 0 else 3) + 6*tokens*32*outputs
    for index, kind in enumerate(config['layer_types']):
        local = kind == 'sliding_attention'
        window = min(tokens, config['sliding_window']) if local else tokens
        pairs = window*(window+1)//2 + max(0, tokens-window)*window
        dim = config['head_dim'] if local else config['global_head_dim']
        attention += (10 if index == 0 else 12)*config['num_attention_heads']*dim*pairs
    return frozen+lora+attention+4*targets*config['vocab_size']*config['hidden_size']
