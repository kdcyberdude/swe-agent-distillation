"""CPU-only provider eligibility for actual checkpoint shapes, not numerical/performance proof."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from vllm.model_executor.kernels.linear import (
    ConchLinearKernel, CutlassW4A8LinearKernel, ExllamaLinearKernel,
    HummingLinearKernel, MacheteLinearKernel, MarlinLinearKernel, TritonW4A16LinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision import MPLinearLayerConfig
from vllm.platforms import PlatformEnum, current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.scalar_type import scalar_types

audit = json.loads(Path(sys.argv[1]).read_text())
shapes = audit['matrix_shapes']
dimensions = {tuple(shape) for shape in shapes.values()}
for layer in range(35):
    for names in [('mlp.gate_proj', 'mlp.up_proj'),
                  ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj')]:
        keys = [f'model.language_model.layers.{layer}.{name}.weight_shape' for name in names]
        if all(key in shapes for key in keys):
            assert len({shapes[key][1] for key in keys}) == 1
            dimensions.add((sum(shapes[key][0] for key in keys), shapes[keys[0]][1]))
providers = [MarlinLinearKernel, TritonW4A16LinearKernel, MacheteLinearKernel,
             ConchLinearKernel, HummingLinearKernel, ExllamaLinearKernel, CutlassW4A8LinearKernel]
rows = []
for capability in (89, 120):
    with patch.object(type(current_platform), '_enum', PlatformEnum.CUDA), \
            patch.object(current_platform, 'get_device_capability', return_value=DeviceCapability(capability // 10, capability % 10)), \
            patch.object(current_platform, 'is_device_capability', side_effect=lambda value: value == capability):
        for n, k in sorted(dimensions):
            config = MPLinearLayerConfig(full_weight_shape=(k, n), partition_weight_shape=(k, n),
                weight_type=scalar_types.uint4b8, act_type=torch.bfloat16, group_size=32, zero_points=False)
            for provider in providers:
                supported, reason = provider.can_implement(config)
                rows.append(dict(capability=capability, N=n, K=k, provider=provider.__name__,
                    eligible=supported and capability >= provider.get_min_capability(), reason=reason))
assert not torch.cuda.is_initialized()
base = Path(importlib.util.find_spec('vllm').origin).parent
sources = {name: (base / name).read_text() for name in
    ['model_executor/kernels/linear/__init__.py',
     'model_executor/kernels/linear/mixed_precision/MPLinearKernel.py'] +
    [f'model_executor/kernels/linear/mixed_precision/{name}.py' for name in
     ('marlin', 'triton_w4a16', 'machete', 'conch', 'humming', 'exllama', 'cutlass')]}
result = dict(checkpoint_config_sha256=audit['checkpoint_config_sha256'], rows=rows,
    checkpoint_shapes_sha256=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),
    quantization='Original symmetric uint4b8/group32, BF16 activations; no requantization',
    device_enumeration_mocked=True, cuda_initialized=False, kernels_executed=False, sources=sources,
    scope='Actual installed eligibility methods, original individual and fused checkpoint matrix dimensions. '
          'Hardware capability is an explicit mocked CPU input. This proves neither real GPU execution, '
          'numerical parity, model quality nor performance. Both capability-query methods are mocked; '
          'the previous CPU fixture omitted get_device_capability, causing its false Marlin rejection. '
          'No backend change is enabled.')
Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({provider.__name__: dict(eligible=sum(r['eligible'] is True for r in rows if r['provider'] == provider.__name__),
    unknown=sum(r['eligible'] is None for r in rows if r['provider'] == provider.__name__),
    total=sum(r['provider'] == provider.__name__ for r in rows),
    rejection_reasons=sorted({r['reason'] for r in rows if r['provider'] == provider.__name__ and r['reason']}))
    for provider in providers}))
