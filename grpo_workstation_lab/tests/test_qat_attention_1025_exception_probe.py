"""CPU checks for exception persistence before distributed teardown."""

import argparse
import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_attention_1025_exception_probe as probe


def test_original_exception_is_fsynced_before_destroy(tmp_path, monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    calls = []
    original_destroy = dist.destroy_process_group
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setattr(probe.base, "source_digest", lambda _base: "a" * 64)

    def destroy():
        receipt = tmp_path / "forward_exception_rank_2.json"
        assert receipt.exists()
        row = json.loads(receipt.read_text())
        assert row["exception_type"] == "builtins.RuntimeError"
        assert row["reason"] == "CUDA out of memory"
        assert row["rank"] == 2
        assert row["source_sha256_from_manifest_unverified"] == "a" * 64
        assert row["utc_time"] and row["adapter_sha256"]
        calls.append("destroy")

    def failing_run(_args):
        try:
            raise RuntimeError("CUDA out of memory")
        finally:
            dist.destroy_process_group()

    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    monkeypatch.setattr(probe.stack, "run", failing_run)
    args = argparse.Namespace(base=probe.base.BASE, phase="forward", output_dir=tmp_path,
                              max_seconds=900, forward_receipt=None)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        probe.run(args)
    assert calls == ["destroy"]
    assert dist.destroy_process_group is destroy
    assert original_destroy is not destroy


def test_receipt_is_exclusive_and_redacts_secrets(tmp_path, monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setenv("LOCAL_RANK", "4")
    monkeypatch.setattr(probe.base, "source_digest", lambda _base: "b" * 64)
    existing = tmp_path / "forward_exception_rank_4.json"
    existing.write_text("existing")
    destroyed = []
    monkeypatch.setattr(dist, "destroy_process_group", lambda: destroyed.append(True))

    def failing_run(_args):
        try:
            raise ValueError("token=private-value")
        finally:
            dist.destroy_process_group()

    monkeypatch.setattr(probe.stack, "run", failing_run)
    args = argparse.Namespace(base=probe.base.BASE, phase="forward", output_dir=tmp_path,
                              max_seconds=900, forward_receipt=None)
    with pytest.raises(ValueError, match="private-value"):
        probe.run(args)
    assert existing.read_text() == "existing"
    assert destroyed == [True]
    row = probe.exception_receipt(ValueError("token=private-value"), 4, "b" * 64)
    assert row["reason"] == "token=[REDACTED]"
    assert "private-value" not in json.dumps(row)


def test_teardown_error_does_not_replace_saved_forward_reason(tmp_path, monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(probe.base, "source_digest", lambda _base: "c" * 64)

    def teardown_error():
        assert (tmp_path / "forward_exception_rank_3.json").exists()
        raise RuntimeError("teardown failed")

    def failing_run(_args):
        try:
            raise MemoryError("forward allocation failed")
        finally:
            dist.destroy_process_group()

    monkeypatch.setattr(dist, "destroy_process_group", teardown_error)
    monkeypatch.setattr(probe.stack, "run", failing_run)
    args = argparse.Namespace(base=probe.base.BASE, phase="forward", output_dir=tmp_path,
                              max_seconds=900, forward_receipt=None)
    with pytest.raises(RuntimeError, match="teardown failed"):
        probe.run(args)
    row = json.loads((tmp_path / "forward_exception_rank_3.json").read_text())
    assert row["exception_type"] == "builtins.MemoryError"
    assert row["reason"] == "forward allocation failed"


def test_clean_forward_followed_by_teardown_error_is_not_forward_error(tmp_path, monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(probe.base, "source_digest", lambda _base: "e" * 64)

    def teardown_error():
        raise RuntimeError("teardown failed after forward")

    def clean_forward(_args):
        try:
            return {"status": "pass"}
        finally:
            dist.destroy_process_group()

    monkeypatch.setattr(dist, "destroy_process_group", teardown_error)
    monkeypatch.setattr(probe.stack, "run", clean_forward)
    args = argparse.Namespace(base=probe.base.BASE, phase="forward", output_dir=tmp_path,
                              max_seconds=900, forward_receipt=None)
    with pytest.raises(RuntimeError, match="teardown failed after forward"):
        probe.run(args)
    assert not (tmp_path / "forward_exception_rank_1.json").exists()
    row = json.loads((tmp_path / "teardown_exception_rank_1.json").read_text())
    assert row["event"] == "qat_attention_1025_teardown_exception"
    assert row["phase"] == "teardown"
    assert row["reason"] == "teardown failed after forward"


def test_mask_boundaries_preserve_original_result(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(probe.base, "source_digest", lambda _base: "d" * 64)
    original = probe.base.sampled_mask
    sentinel = object()
    monkeypatch.setattr(probe.base, "sampled_mask", lambda _mask, _kind: sentinel)
    sampled = probe.base.sampled_mask
    monkeypatch.setattr(probe.stack, "run", lambda _args: probe.base.sampled_mask(None, "full_attention"))
    args = argparse.Namespace(base=probe.base.BASE, phase="forward", output_dir=tmp_path,
                              max_seconds=900, forward_receipt=None)
    assert probe.run(args) is sentinel
    assert probe.base.sampled_mask is sampled
    rows = [json.loads(line) for line in (tmp_path / "mask_sample_rank_0.jsonl").read_text().splitlines()]
    assert [(row["event"], row["kind"]) for row in rows] == [
        ("enter", "full_attention"), ("exit", "full_attention")]
    assert not (tmp_path / "forward_exception_rank_0.json").exists()
    assert original is not sampled


def test_deadline_and_phase_are_bounded(tmp_path):
    for phase, seconds in (("backward", 900), ("forward", 901), ("forward", 0)):
        args = argparse.Namespace(base=probe.base.BASE, phase=phase, output_dir=tmp_path,
                                  max_seconds=seconds, forward_receipt=None)
        with pytest.raises(ValueError, match="forward phase"):
            probe.run(args)
