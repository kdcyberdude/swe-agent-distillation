"""Check installed native backend configuration/filtering without an engine or CUDA."""
import json

import torch
from vllm.config import DeviceConfig, KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import _get_linear_backend, _resolve_backend_kernels
from vllm.model_executor.kernels.linear.mixed_precision.humming import HummingLinearKernel
from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel

assert not torch.cuda.is_initialized()
kernel = KernelConfig(linear_backend_per_quant={'mixed_precision':'humming'})
config = VllmConfig(device_config=DeviceConfig(device='cuda'), kernel_config=kernel)
with set_current_vllm_config(config):
    assert _get_linear_backend(quantization='mixed_precision') == 'humming'
    assert _get_linear_backend(quantization='unquantized') == 'auto'
    selected = _resolve_backend_kernels([MarlinLinearKernel,HummingLinearKernel],
        'mixed-precision',quantization='mixed_precision')
    assert selected == [HummingLinearKernel]
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,selected=[c.__name__ for c in selected],
    CUDA_initialized=False,engine_instantiated=False,
    scope='Actual native configuration and backend-list filtering only. No hardware eligibility, '
          'weight conversion, kernel execution, model/runtime compatibility, numerics or performance qualification.')))
