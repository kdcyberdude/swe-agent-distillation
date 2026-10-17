import pytest
import torch

from benchmarks.training_perf.inference_qwen_fp8_worker import fingerprint, select_tables
from benchmarks.training_perf.inference_qwen_fp8_tiles import tile


def test_only_qualified_decode_tiles_are_selected_and_prefill_stays_native():
    def row(m, arch=120, passed=True, speedup=1.2):
        return dict(arch=arch, shape=[m, 5120, 17408], config=tile(16, 32), passed=passed,
                    finite=True, native_bf16_identical=True, speedup=speedup,
                    candidate_error=dict(relative_l2=.002, max_error_over_reference_rms=.004))
    rows = [row(1), row(6, speedup=1.09), row(30, passed=False), row(2048, speedup=3), row(6, arch=89)]
    tables = select_tables(rows, 120)
    configs = tables[5120, 17408]
    assert configs[1] == tile(16, 32) and configs[6] == tile(64, 128)
    assert configs[30] == tile(64, 128)
    for m in (33, 64, 128, 512, 1024, 2047, 2048, 8192):
        selected = configs[min(configs, key=lambda size: abs(size - m))]
        assert selected == tile(64, 128)
    assert all(config == tile(64, 128) for config in tables[34816, 5120].values())
    rows[0]["config"]["BLOCK_SIZE_K"] = 256
    with pytest.raises(ValueError, match="preserve K128"):
        select_tables(rows, 120)


def test_tensor_fingerprints_use_logical_contiguous_order_and_exact_bytes():
    value = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.bfloat16).t()
    assert fingerprint(value) == fingerprint(value.contiguous())
    different = value.clone()
    different[0, 0] = 5
    assert fingerprint(value) != fingerprint(different)
