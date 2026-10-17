import pytest

from benchmarks.training_perf.inference_qwen_prepare import validate_config


def test_qwen_fp8_admission_rejects_existing_bf16_and_missing_mtp():
    config = dict(architectures=["Qwen3_5ForConditionalGeneration"],
                  quantization_config=dict(quant_method="fp8", fmt="e4m3",
                                           weight_block_size=[128, 128]),
                  text_config=dict(mtp_num_hidden_layers=1))
    validate_config(config)
    with pytest.raises(ValueError, match="block-FP8"):
        validate_config({**config, "quantization_config": {}})
    with pytest.raises(ValueError, match="MTP"):
        validate_config({**config, "text_config": {}})
