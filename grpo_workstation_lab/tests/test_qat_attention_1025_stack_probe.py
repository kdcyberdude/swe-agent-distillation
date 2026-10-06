"""CPU checks for the separate stall diagnostic."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_attention_1025_stack_probe as probe


def test_operation_boundaries_and_original_call_restored(monkeypatch):
    torch = pytest.importorskip("torch")
    functional = torch.nn.functional
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return args[0]

    monkeypatch.setattr(functional, "scaled_dot_product_attention", original)

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Identity()
            self.v_proj = torch.nn.Identity()

        def forward(self, x):
            q = self.q_proj(x)
            v = self.v_proj(x)
            return functional.scaled_dot_product_attention(q, q, v, is_causal=True)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attention()

        def forward(self, x):
            return self.self_attn(x)

    policy = SimpleNamespace(text_model=SimpleNamespace(
        layers=torch.nn.ModuleList(Layer() for _ in range(60))))
    rows = []
    close = probe.install_operation_trace(policy, rows.append)
    try:
        x = torch.ones(1, 1, 1, 1)
        assert torch.equal(policy.text_model.layers[0](x), x)
    finally:
        close()
    assert functional.scaled_dot_product_attention is original
    assert [row["boundary"] + ":" + row["event"] for row in rows] == [
        "q_proj:enter", "q_proj:exit", "v_proj:enter", "v_proj:exit",
        "sdpa_call:enter", "sdpa_call:exit"]
    assert len(calls) == 1 and calls[0][1] == {"is_causal": True}


def test_sigusr1_stack_dump_in_child_process(tmp_path):
    script = """
import faulthandler, os, signal
from pathlib import Path
path = Path(os.environ['STACK_PATH'])
with path.open('x') as output:
    faulthandler.register(signal.SIGUSR1, file=output, all_threads=True, chain=False)
    os.kill(os.getpid(), signal.SIGUSR1)
    faulthandler.unregister(signal.SIGUSR1)
"""
    path = tmp_path / "stack.txt"
    env = {**os.environ, "STACK_PATH": str(path)}
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=10)
    assert "Current thread" in path.read_text()


def test_manifest_is_new_and_bounded():
    manifest = json.loads((LAB / "experiments/Q0A1025MATH_STACK/manifest.json").read_text())
    assert manifest["id"] == "Q0A1025MATH_STACK"
    assert manifest["sequence_tokens"] == 1025
    assert manifest["optimizer_step"] is False
    assert manifest["phase"] == "forward"
    assert manifest["resource_request"]["timeout_seconds"] == 900
    assert manifest["resource_request"]["memory_swap_max_bytes"] == 0
    assert manifest["telemetry_plan"]["no_progress_stop_seconds"] == 120
    assert manifest["stack_signal"]["max_signals_per_rank"] == 1
