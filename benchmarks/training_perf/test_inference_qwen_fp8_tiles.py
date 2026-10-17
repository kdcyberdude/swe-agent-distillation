import torch

from benchmarks.training_perf.inference_qwen_fp8_tiles import loaded_scale, reference, tile


def test_subtiles_keep_per_128_column_and_k_block_scales_and_full_dot():
    a = torch.ones(2, 256).to(torch.float8_e4m3fn)
    weight = torch.ones(256, 256).to(torch.float8_e4m3fn)
    a_scale = torch.tensor([[2., 3.], [5., 7.]])
    weight_scale = torch.tensor([[11., 13.], [17., 19.]])
    result = reference(a, weight, a_scale, weight_scale, torch.tensor([0, 1]),
                       torch.tensor([0, 31, 63, 127, 128, 255]))
    assert result[0].tolist() == [128 * (2 * 11 + 3 * 13)] * 4 + [128 * (2 * 17 + 3 * 19)] * 2
    assert result[1, 4] == 128 * (5 * 17 + 7 * 19)
    for m, n in ((16, 32), (16, 64), (16, 128), (32, 64), (32, 128)):
        assert tile(m, n)["BLOCK_SIZE_K"] == 128


def test_scale_loading_is_the_native_lossless_bf16_to_fp32_copy():
    values = torch.tensor([.03125, .123456, 2.25], dtype=torch.bfloat16)
    result = loaded_scale(values)
    assert result.dtype == torch.float32 and torch.equal(result.double(), values.double())
