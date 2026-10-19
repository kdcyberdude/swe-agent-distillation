import pytest
import torch
import json
from types import SimpleNamespace
from torch._subclasses.fake_tensor import FakeTensorMode

from benchmarks.training_perf.inference_mirage_worker import MirageWorker, mirage_linear, select_tiles
from benchmarks.training_perf.mirage_projection import fp64_reference
from benchmarks.training_perf.mirage_projection_tune import PartitionedHead


def row(target=120, candidate=5, passed=True, k=1536, n=24576):
    return dict(target=target, k=k, n=n, operation_screen_passed=passed,
                native_cold_us=[10, 10, 10], mirage_cold_us=[candidate] * 3,
                tile_n=16, tile_k=512)


def test_only_faster_numerically_screened_actual_model_shapes_are_eligible():
    rows = [row(candidate=12), row(target=89), row(passed=False), row(n=6144)]
    assert select_tiles(rows, 120) == {}
    assert select_tiles(rows + [row()], 120)[(1536, 24576)]["speedup"] == 2


def test_full_precision_qat_head_can_qualify_without_replacing_packed_linears():
    assert (5376, 262144) in select_tiles([row(k=5376, n=262144)], 120)
    assert select_tiles([row(k=5376, n=21504)], 120) == {}


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 0, -1])
def test_invalid_component_timing_cannot_enable_a_projection(value):
    assert select_tiles([row(candidate=value)], 120) == {}


def test_fake_operator_preserves_batch_shape_and_dtype_without_cuda():
    with FakeTensorMode():
        x = torch.empty(6, 1536, dtype=torch.bfloat16)
        weight = torch.empty(24576, 1536, dtype=torch.bfloat16)
        output = mirage_linear(x, weight, "fake-only")
        assert output.shape == (6, 24576)
        assert output.dtype == torch.bfloat16


def test_disabled_activation_audit_cannot_claim_uninitialized_inputs_as_evidence(tmp_path, monkeypatch):
    def no_cuda():
        raise AssertionError("A skipped audit must not read CUDA state")
    monkeypatch.setattr(torch.cuda, "synchronize", no_cuda)
    worker = SimpleNamespace(mirage_audit_inputs=False, mirage_selection={},
                             parallel_config=SimpleNamespace(rank=0))
    assert MirageWorker.mirage_report(worker, tmp_path) == {"layers": 0, "auditing_enabled": False}
    report = json.loads((tmp_path / "rank0/summary.json").read_text())
    assert report["layers"] == [] and report["auditing_enabled"] is False


def test_chunked_reference_preserves_all_output_columns():
    torch.manual_seed(42)
    x = torch.randn(1, 8, dtype=torch.bfloat16)
    weight = torch.randn(9001, 8, dtype=torch.bfloat16)
    torch.testing.assert_close(fp64_reference(x, weight), x.double() @ weight.double().t(),
                               rtol=1e-12, atol=1e-12)


def test_head_partition_preserves_column_order_and_full_reductions():
    starts = []
    class Dot:
        def __call__(self, inputs):
            x, weight = inputs
            assert weight.shape == (8, 65536)
            starts.append(weight[0, 0].item())
            return [x @ weight]
    x = torch.ones(1, 8, dtype=torch.float64)
    columns = torch.arange(262144, dtype=torch.float64)
    weight = columns.unsqueeze(0).expand(8, -1)
    actual = PartitionedHead(Dot())(inputs=[x, weight])[0]
    torch.testing.assert_close(actual, (8 * columns).unsqueeze(0), rtol=0, atol=0)
    assert starts == [0, 65536, 131072, 196608]
