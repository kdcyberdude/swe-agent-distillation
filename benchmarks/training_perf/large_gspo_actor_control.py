"""Reuse retained native inference controls for a fresh resident learner.

The current actor executes both probes. Only the unchanged seed7 native
reference is reused; the resident learner does not pretend to run cached decode.
"""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace


def states(plan, torch, ids, *, decode, audit):
    rank = int(os.environ['RANK'])
    paths = plan['native_actor_controls'][rank]
    path = Path(paths['decode' if decode else 'prefill'])
    retained = torch.load(path, map_location='cpu', weights_only=True)
    if not torch.equal(ids.cpu(), retained['input_ids']):
        raise ValueError('Actual actor probe differs from retained native control')
    audit.setdefault('native_actor_control_reuse', []).append(dict(path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), initial_adapter_seed=7, cached_decode=decode,
        native_control_executed_in_current_run=False,
        comparison_contract='Fresh actor output must match retained native bytes'))
    return SimpleNamespace(last_hidden_state=retained['native'].to(ids.device), past_key_values=None)


def k_references(torch, policy, base):
    """Same represented BF16 K matrices as the unchanged native loader."""
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    from safetensors import safe_open
    scheme = QuantizationConfig.model_validate(json.loads((base/'config.json').read_text())['quantization_config']).config_groups['group_0']
    references = {}
    with safe_open(base/'model.safetensors', framework='pt', device='cpu') as reader:
        for name, module in policy.named_modules():
            if not name.endswith('.self_attn.k_proj'):
                continue
            spec = module._actor_native_marlin_spec
            key = str(tuple(spec['shape']))
            if key in references:
                continue
            packed = {field: reader.get_tensor(spec['stem']+'.'+field)
                      for field in ('weight_packed', 'weight_scale', 'weight_shape')}
            weight = PackedQuantizationCompressor.decompress(packed, scheme)['weight'].to(torch.bfloat16)
            if tuple(weight.shape) != tuple(spec['shape']):
                raise ValueError('Native K checkpoint shape changed')
            references[key] = weight.to('cuda')
    if len(references) != 2:
        raise ValueError('Two native local/global K reference geometries required')
    return references
