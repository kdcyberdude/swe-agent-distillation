"""Run native Triton weight preparation on CPU and verify exact integer/scale semantics."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from safetensors import safe_open
from vllm.model_executor.kernels.linear.mixed_precision import MPLinearLayerConfig
from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import TritonW4A16LinearKernel
from vllm.model_executor.parameter import GroupQuantScaleParameter, PackedvLLMParameter
from vllm.platforms import PlatformEnum, current_platform
from vllm.scalar_type import scalar_types

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from inference_adk_qat_numeric import unpack_w4a16

model, output = Path(sys.argv[1]), Path(sys.argv[2])
control = json.loads((Path(__file__).parent / 'weight_rounding_audit_v19_v2.json').read_text())
assert hashlib.sha256((model / 'config.json').read_bytes()).hexdigest() == control['checkpoint_config_sha256']
cases = [[row['matrix']] for row in control['matrices']]
for layer in (0, 14):
    cases.append([f'model.language_model.layers.{layer}.self_attn.{part}_proj' for part in ('q', 'k', 'v')])
for layer in (0, 15):
    cases.append([f'model.language_model.layers.{layer}.mlp.{part}_proj' for part in ('gate', 'up')])
fingerprint = lambda tensor: hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
records = []
with safe_open(model / 'model.safetensors', framework='pt', device='cpu') as tensors, \
        patch.object(type(current_platform), '_enum', PlatformEnum.CUDA), \
        patch('vllm.model_executor.parameter.get_tensor_model_parallel_rank', return_value=0), \
        patch('vllm.model_executor.parameter.get_tensor_model_parallel_world_size', return_value=1):
    for names in cases:
        packed = torch.cat([tensors.get_tensor(name + '.weight_packed') for name in names], dim=0)
        scales = torch.cat([tensors.get_tensor(name + '.weight_scale') for name in names], dim=0)
        if len(names) == 1:
            old = next(row for row in control['matrices'] if row['matrix'] == names[0])
            assert fingerprint(packed) == old['packed_sha256'] and fingerprint(scales) == old['scales_sha256']
        n, k = packed.shape[0], packed.shape[1] * 8
        config = MPLinearLayerConfig(full_weight_shape=(k, n), partition_weight_shape=(k, n),
            weight_type=scalar_types.uint4b8, act_type=torch.bfloat16, group_size=32, zero_points=False)
        assert TritonW4A16LinearKernel.can_implement(config)[0]
        layer = torch.nn.Module()
        loader = lambda *args: None  # Metadata only; actual checkpoint tensors are already loaded.
        layer.weight_packed = PackedvLLMParameter(data=packed.clone(), input_dim=1, output_dim=0,
            packed_dim=1, packed_factor=8, weight_loader=loader)
        layer.weight_scale = GroupQuantScaleParameter(data=scales.clone(), input_dim=1, output_dim=0,
            weight_loader=loader)
        kernel = TritonW4A16LinearKernel(config, 'weight_packed', 'weight_scale')
        kernel.process_weights_after_loading(layer)
        prepared, prepared_scales, zeros = kernel._get_weight_params(layer)
        assert tuple(prepared.shape) == (k, n // 8) and tuple(prepared_scales.shape) == (k // 32, n)
        assert zeros is None and torch.equal(prepared_scales, scales.t())
        # Decode the provider's packed N axis independently of the checkpoint's packed K axis.
        shifts = torch.arange(8) * 4
        integers = ((prepared.to(torch.int64)[..., None] >> shifts) & 15).reshape(k, n) - 8
        decoded = integers.to(torch.float64) * prepared_scales.to(torch.float64).repeat_interleave(32, dim=0)
        assert torch.equal(decoded.t(), unpack_w4a16(packed, scales))
        records.append(dict(matrices=names, shape=[n, k], elements=n * k,
            original_packed_sha256=fingerprint(packed), original_scales_sha256=fingerprint(scales),
            prepared_packed_sha256=fingerprint(prepared), prepared_scales_sha256=fingerprint(prepared_scales),
            exact_group32_integer_scale_semantics=True))
assert not torch.cuda.is_initialized()
source = Path(importlib.util.find_spec('vllm').origin).parent / 'model_executor/kernels/linear/mixed_precision/triton_w4a16.py'
result = dict(cases=records, elements=sum(row['elements'] for row in records),
    native_preparation_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    checkpoint_config_sha256=control['checkpoint_config_sha256'], torch_version=torch.__version__,
    mocked_metadata=['CUDA platform classification', 'TP rank0/world1'], CUDA_initialized=False,
    GPU_kernels_executed=False, production_backend_changed=False,
    scope='Native provider preparation executes on actual checkpoint tensors on CPU, including fused QKV/gate-up. '
          'All original group32 integer/scale products remain exact after native repacking. '
          'This is a layout/semantic proof, not a real GPU GEMM, model-quality or performance qualification.')
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(cases=len(records), checked_elements=result['elements'], exact=True, CUDA_initialized=False)))
