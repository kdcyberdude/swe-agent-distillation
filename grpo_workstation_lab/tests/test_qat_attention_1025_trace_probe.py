"""CPU checks of the separately versioned per-layer trace."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_attention_1025_trace_probe as trace_probe


def test_hook_records_both_sides_of_registered_layer_hooks():
    torch = pytest.importorskip("torch")

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Identity()

        def forward(self, x):
            return self.self_attn(x)

    layers = torch.nn.ModuleList(Layer() for _ in range(60))
    markers = []
    layers[0].register_forward_pre_hook(lambda _m, _a, _k: markers.append("existing_pre"), with_kwargs=True)
    layers[0].register_forward_hook(lambda _m, _a, _k, _o: markers.append("existing_post"), with_kwargs=True)
    rows = []
    handles = trace_probe.install_layer_trace(SimpleNamespace(
        text_model=SimpleNamespace(layers=layers)), rows.append)
    try:
        layers[0](torch.ones(1))
    finally:
        for handle in handles:
            handle.remove()
    assert markers == ["existing_pre", "existing_post"]
    assert [(row["boundary"], row["event"]) for row in rows] == [
        ("layer_prepend", "enter"), ("layer_after_registered_hooks", "enter"),
        ("attention", "enter"), ("attention", "exit"),
        ("layer_post_prepend", "exit"), ("layer_post_after_registered_hooks", "exit")]
    assert all(row["elapsed_ms"] >= 0 for row in rows if row["event"] == "exit")
    assert len(handles) == 360


def test_reject_wrong_topology():
    with pytest.raises(RuntimeError, match="60"):
        trace_probe.install_layer_trace(SimpleNamespace(
            text_model=SimpleNamespace(layers=[])), lambda _row: None)


def test_manifest_is_isolated_and_pinned():
    manifest = json.loads((LAB / "experiments/Q0A1025MATH_TRACE/manifest.json").read_text())
    assert manifest["id"] == "Q0A1025MATH_TRACE"
    assert manifest["status"] == "cpu_prepared_not_authorized_for_gpu"
    assert manifest["sequence_tokens"] == 1025
    assert manifest["optimizer_step"] is False
    assert manifest["resource_request"]["artifact_root"] == str(LAB / "experiments/Q0A1025MATH_TRACE")
    assert manifest["resource_request"]["timeout_seconds"] == 900
    assert manifest["resource_request"]["memory_swap_max_bytes"] == 0
    assert manifest["command"][manifest["command"].index("--max-seconds") + 1] == "900"
    for path, digest in manifest["code_sha256"].items():
        assert hashlib.sha256((LAB.parent / path).read_bytes()).hexdigest() == digest
