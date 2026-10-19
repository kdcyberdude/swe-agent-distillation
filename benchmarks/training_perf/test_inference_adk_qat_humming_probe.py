import json
from types import SimpleNamespace

import pytest
import torch

import inference_adk_qat_humming_probe as probe


@pytest.mark.parametrize('projection,parts', [
    ('qkv_proj', ['q', 'k', 'v']),
    ('gate_up_proj', ['gate', 'up']),
    ('down_proj', ['down']),
])
def test_fused_partitions_keep_original_checkpoint_order(projection, parts):
    requested = []
    class File:
        def get_slice(self, name):
            requested.append(name)
            return SimpleNamespace(get_shape=lambda: [len(requested)*128, 16])
    sizes = probe.output_partitions(File(), 'layers.0.self_attn.'+projection)
    assert sizes == [128*(index+1) for index in range(len(parts))]
    assert requested == [f'model.language_model.layers.0.self_attn.{part}_proj.weight_packed' for part in parts]


@pytest.mark.parametrize('wrong_accumulation', [False, True])
def test_actual_converter_receives_fused_layer_metadata_before_conversion(monkeypatch, wrong_accumulation):
    from vllm.model_executor.kernels.linear.mixed_precision.humming import HummingLinearKernel
    observed = []
    def convert(kernel, layer):
        observed.append((layer.input_size_per_partition, layer.output_partition_sizes,
            layer.params_dtype, layer.has_bias))
        assert not hasattr(layer, '_humming_input_quant_config')
        kernel.compute_config = json.dumps(dict(use_batch_invariant=False,
            use_f16_accum=wrong_accumulation, gemm_type='dense'))
    def prepare(kernel_class, packed, scales):
        assert packed.device.type == scales.device.type == 'cpu'
        kernel = kernel_class.__new__(kernel_class)
        layer = torch.nn.Module()
        kernel.process_weights_after_loading(layer)
        return kernel, layer
    monkeypatch.setattr(HummingLinearKernel, 'process_weights_after_loading', convert)
    monkeypatch.setattr(probe.original, 'prepared_kernel', prepare)
    packed = torch.zeros((24, 16), dtype=torch.int32)
    scales = torch.ones((24, 4), dtype=torch.bfloat16)
    if wrong_accumulation:
        with pytest.raises(ValueError, match='accumulation/input policy'):
            probe.prepare_humming(packed, scales, [8, 8, 8])
    else:
        probe.prepare_humming(packed, scales, [8, 8, 8])
    assert observed == [(128, [8, 8, 8], torch.bfloat16, False)]
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('scales,partitions', [
    (torch.ones((24, 4), dtype=torch.float16), [8, 8, 8]),
    (torch.ones((24, 8), dtype=torch.bfloat16), [8, 8, 8]),
    (torch.ones((24, 4), dtype=torch.bfloat16), [8, 8]),
])
def test_changed_scale_precision_grouping_or_fused_rows_are_rejected(scales, partitions):
    with pytest.raises(ValueError, match='original fused int4/group32'):
        probe.prepare_humming(torch.zeros((24, 16), dtype=torch.int32), scales, partitions)
    assert not torch.cuda.is_initialized()


def test_real_compute_config_disables_reduced_accumulation_and_input_policy_changes(monkeypatch):
    monkeypatch.setenv('VLLM_HUMMING_USE_F16_ACCUM', '1')
    monkeypatch.setenv('VLLM_BATCH_INVARIANT', '1')
    config = probe.configure_precision()
    assert config == dict(use_batch_invariant=False, use_f16_accum=False, gemm_type='dense')
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    assert not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    assert not torch.cuda.is_initialized()
