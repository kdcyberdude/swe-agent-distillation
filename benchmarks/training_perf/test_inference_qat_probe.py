import torch

from benchmarks.training_perf.inference_qat_probe import references


def test_signed_int4_order_group_scales_and_complete_dot_products():
    words = [0x76543210, 0xFEDCBA98 - 2**32] * 2
    packed = torch.tensor([words, words], dtype=torch.int32)
    scales = torch.tensor([[2], [.5]], dtype=torch.bfloat16)
    x = torch.arange(1, 33, dtype=torch.bfloat16).unsqueeze(0)
    weights = torch.tensor(list(range(-8, 8)) * 2, dtype=torch.float64)
    expected = (x.double() @ weights).unsqueeze(0) * scales.double().t()
    exact, rounded = references(x, packed, scales)
    torch.testing.assert_close(exact, expected, rtol=0, atol=0)
    torch.testing.assert_close(rounded, expected, rtol=0, atol=0)


def test_reference_reports_bf16_dequant_rounding_separately_from_stored_scales():
    packed = torch.tensor([[0x76543210, 0xFEDCBA98 - 2**32] * 2], dtype=torch.int32)
    scale = torch.tensor([[1.0078125]], dtype=torch.bfloat16)
    x = torch.zeros(1, 32, dtype=torch.bfloat16)
    x[0, 15] = 1
    exact, rounded = references(x, packed, scale)
    assert exact.item() == 7 * 1.0078125
    assert rounded.item() == torch.tensor(7 * 1.0078125, dtype=torch.bfloat16).item()
    assert exact.item() != rounded.item()
