"""CPU contract checks for the 1,025-token boundary proposal."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_attention_1025_probe as probe


def mask(kind):
    torch = pytest.importorskip("torch")
    query = torch.arange(probe.LENGTH)[:, None]
    key = torch.arange(probe.LENGTH)[None, :]
    valid = key <= query
    if kind == "sliding_attention":
        valid &= key >= query - 1023
    return torch.where(valid, 0.0, -1e9)[None, None]


def test_actual_boundary_mask_contents():
    sliding = probe.sampled_mask(mask("sliding_attention"), "sliding_attention")
    full = probe.sampled_mask(None, "full_attention", is_causal=True)
    assert sliding["1023"]["first_allowed_key"] == 0
    assert sliding["1024"]["first_allowed_key"] == 1
    assert sliding["1024"]["key_0_allowed"] is False
    assert full["1024"]["first_allowed_key"] == 0
    assert full["1024"]["allowed_key_count"] == 1025
    assert full["1024"]["representation"] == "implicit_sdpa_is_causal"


def test_mask_rejects_missing_sliding_and_future_key():
    torch = pytest.importorskip("torch")
    with pytest.raises(RuntimeError, match="Incorrect"):
        probe.sampled_mask(mask("full_attention"), "sliding_attention")
    bad = mask("sliding_attention")
    bad[0, 0, 1023, 1024] = 0
    with pytest.raises(RuntimeError, match="Incorrect"):
        probe.sampled_mask(bad, "sliding_attention")
    with pytest.raises(RuntimeError, match="no causal"):
        probe.sampled_mask(None, "full_attention", is_causal=False)
    with pytest.raises(RuntimeError, match="explicit dense"):
        probe.sampled_mask(None, "sliding_attention", is_causal=True)
    with pytest.raises(RuntimeError, match="explicit dense"):
        probe.sampled_mask(torch.ones(1, 1025), "sliding_attention")


def test_backward_requires_matching_forward_and_memory_margin():
    receipt = {"status": "pass", "phase": "forward", "sequence_tokens": 1025,
               "source_sha256_from_manifest_unverified": "source", "all_mask_layers_checked": 60,
               "optimizer_step": False, "peak_cuda_reserved_gib": 14.9,
               "max_abs_logprob_reference_delta": 0.001, "rank": 2,
               "allocator_guard": {"allocator_cap_gib": 19.0}}
    probe.forward_receipt_gate(receipt, "source", 2)
    probe.forward_receipt_gate({**receipt, "peak_cuda_reserved_gib": 16.9,
                                "allocator_guard": {"allocator_cap_gib": 21.0}}, "source", 2)
    for change in ({"peak_cuda_reserved_gib": 15.1}, {"phase": "backward"},
                   {"source_sha256_from_manifest_unverified": "other"},
                   {"max_abs_logprob_reference_delta": 0.1}, {"rank": 3}):
        with pytest.raises(RuntimeError):
            probe.forward_receipt_gate({**receipt, **change}, "source", 2)


def test_manifest_phase_gates_and_source_hash():
    forward = json.loads((LAB / "experiments/Q0A1025MATH/manifest.forward.proposal.json").read_text())
    backward = json.loads((LAB / "experiments/Q0A1025MATH/manifest.backward.proposal.json").read_text())
    script = LAB / "adapters/qat_attention_1025_probe.py"
    digest = hashlib.sha256(script.read_bytes()).hexdigest()
    for manifest, phase in ((forward, "forward"), (backward, "backward")):
        assert manifest["status"] != "authorized_for_gpu"
        assert manifest["sequence_tokens"] == 1025
        assert manifest["gradient_checkpointing"] is (phase == "backward")
        assert manifest["optimizer_step"] is False
        assert manifest["code_sha256"]["grpo_workstation_lab/adapters/qat_attention_1025_probe.py"] == digest
        assert manifest["resource_request"]["memory_swap_max_bytes"] == 0
        assert manifest["resource_request"]["timeout_seconds"] == 1800
        assert manifest["command"][manifest["command"].index("--phase") + 1] == phase
        assert "--output-dir" in manifest["command"]
        peaks = manifest["resource_request"]["per_gpu_peak_vram_gib_estimate_by_index"]
        assert len(peaks) == 6 and peaks[2:5] == [21, 21, 21]
    assert backward["required_forward_receipt"]
    assert "--forward-receipt" in backward["command"]
    launch = json.loads((LAB / "experiments/Q0A1025MATH_FORWARD/manifest.json").read_text())
    assert launch["id"] == "Q0A1025MATH_FORWARD"
    assert launch["resource_request"]["artifact_root"] == str(LAB / "experiments/Q0A1025MATH_FORWARD")
    assert launch["code_sha256"]["grpo_workstation_lab/adapters/qat_attention_1025_probe.py"] == digest


def test_backward_argument_requires_receipt():
    args = argparse.Namespace(base=probe.BASE, phase="backward", forward_receipt=None,
                              output_dir=LAB, max_seconds=1800)
    with pytest.raises(ValueError, match="receipt"):
        probe.validate_args(args)
