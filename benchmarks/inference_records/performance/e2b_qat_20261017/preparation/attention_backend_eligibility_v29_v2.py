"""CPU-only original native attention eligibility and Gemma default-policy proof."""
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config import AttentionConfig
from vllm.model_executor.models.config import Gemma4Config
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.flashinfer import FlashInferBackend
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.triton_flashinfer import TritonFlashInferBackend

config, output = map(Path, sys.argv[1:])
assert hashlib.sha256(config.read_bytes()).hexdigest() == 'd1b2018bd9bd9459ce40b2998c0e32ab7df693053520cfbcdcf47a93cd4410d7'
t = json.loads(config.read_text())['text_config']
rows = []
for cap in (DeviceCapability(8, 9), DeviceCapability(12, 0)):
    for width in (t['head_dim'], t['global_head_dim']):
        args = dict(head_size=width, dtype=torch.bfloat16, kv_cache_dtype='auto',
            block_size=16, use_mla=False, has_sink=False, use_sparse=False,
            use_mm_prefix=False, use_per_head_quant_scales=False,
            device_capability=cap, attn_type='decoder', has_sliding_window=width == 256)
        invalid = FlashInferBackend.validate_configuration(**args)
        rows.append(dict(capability=list(cap), head_size=width,
            FlashInfer_invalid_reasons=invalid,
            composite_supports_capability=TritonFlashInferBackend.supports_compute_capability(cap)))
class Arch(list):
    total_num_hidden_layers = t['num_hidden_layers']
arch = Arch(SimpleNamespace(head_size=t['head_dim'] if kind == 'sliding_attention'
    else t['global_head_dim']) for kind in t['layer_types'])
model = SimpleNamespace(model_arch_config=arch, hf_text_config=SimpleNamespace(layer_types=t['layer_types']))
policies = []
with patch('vllm.v1.attention.backends.fa_utils.is_fa_version_supported', return_value=False):
    for backend in (None, AttentionBackendEnum.FLASHINFER):
        attention = AttentionConfig(backend=backend, use_trtllm_attention=False)
        Gemma4Config.verify_and_update_config(SimpleNamespace(model_config=model, attention_config=attention))
        policies.append(dict(requested=str(backend), actual=str(attention.backend),
            use_trtllm_attention=attention.use_trtllm_attention))
assert all(not row['FlashInfer_invalid_reasons'] for row in rows)
assert policies[0]['actual'].endswith('TRITON_ATTN') and policies[1]['actual'].endswith('FLASHINFER')
assert not torch.cuda.is_initialized()
files = {inspect.getfile(c) for c in (Gemma4Config, FlashInferBackend, TritonFlashInferBackend)}
result = dict(passed=True, cases=rows, default_policy=policies,
    versions={name:importlib.metadata.version(name) for name in ('vllm','torch','flashinfer-python')},
    source_sha256={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in files},
    mocked_metadata=['FA4 unavailable in default-policy fixture only'], CUDA_initialized=False,
    scope='Actual native validation for text-only BF16/GQA/head256local512window/head512global '
        'on supplied SM89/SM120 metadata. No CUDA context, model, GPU kernel, numerical or speed proof. '
        'The native Triton/FlashInfer composite is SM100-only in this image; plain FlashInfer '
        'eligibility does not establish FA2 runtime execution. Explicit backend avoids Gemma fallback.')
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
