"""CPU-only apply-order and behavior checks for the #129 patch stack."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
PATCHES = (
    "resum_train_step_one_task_diagnostic_candidate.patch",
    "resum_train_step_skip_zero_advantage_candidate.patch",
    "resum_base_rich_4079_collect_candidate.patch",
    "resum_train_step_rich_4079_stacked_candidate.patch",
)
SOURCE_HASHES = {
    "resum_collect.py": "5ca18384e46b51264ddb8a7afee253fb940b80033658642add3799b0df04ba7d",
    "resum_training.py": "b19f10d4da1818cac906b89b5da9df3cac9cc8c5e77c07762f7f85a7179b05bd",
}
APPLIED_SOURCE_HASHES = {
    "resum_collect.py": "071e5b95f146b2e06bc12b59ddaa1654ad385496b3b145bc440c4ae11ee18178",
    "resum_training.py": "713db91af3091e278d29a1e49cbbacfea8d8699e189e97ad1d548561295521ad",
}
APPLIED_PATCHES = (
    "resum_train_step_one_task_diagnostic_candidate.patch",
    "resum_train_step_skip_zero_advantage_candidate.patch",
    "resum_train_step_rich_4079_stacked_candidate.patch",
    "resum_train_step_parity_coverage_candidate.patch",
    "resum_post_update_hf_capture_candidate.patch",
    "resum_base_rich_4079_collect_candidate.patch",
)


def test_requested_patch_order_and_task_guards(tmp_path, monkeypatch):
    target = tmp_path / "benchmarks"
    target.mkdir()
    for name, digest in APPLIED_SOURCE_HASHES.items():
        source = ROOT / "benchmarks" / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
        (target / name).write_bytes(source.read_bytes())
    for name in reversed(APPLIED_PATCHES):
        subprocess.run(["patch", "-s", "--fuzz=0", "-R", "-p1", "-d", str(tmp_path), "-i",
                        str(Path(__file__).with_name(name))], check=True)
    for name, digest in SOURCE_HASHES.items():
        assert hashlib.sha256((target / name).read_bytes()).hexdigest() == digest
    for name in PATCHES:
        subprocess.run(["patch", "-s", "--fuzz=0", "-p1", "-d", str(tmp_path), "-i",
                        str(Path(__file__).with_name(name))], check=True)

    modules = {}
    for name in ("resum_training", "resum_collect"):
        spec = importlib.util.spec_from_file_location(name, target / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "ROOT", ROOT)
        modules[name] = module
    trainer, collect = modules["resum_training"], modules["resum_collect"]
    monkeypatch.setattr(collect, "SPLITS", ROOT / "benchmarks/resum_task_splits.json")
    extension = collect.jobs(collect.EXTENSION_BATCH, tmp_path / "new_collection")
    assert len(extension) == 4
    assert {(job["task_number"], job["task_id"], job["seed"]) for job in extension} == {
        (129, "rich_4079", seed) for seed in (42, 43, 44, 45)}
    assert collect.policy_version(collect.EXTENSION_BATCH) == "base"
    assert "rich_4079" in trainer.allowed_train_step_tasks()
    assert "rich_4079" not in {x["instance_id"] for x in
                               json.loads(collect.SPLITS.read_text())["training_smoke"]}
    with pytest.raises(ValueError, match="four task groups"):
        trainer._train_task_group_metadata([type("R", (), {"task_id": "rich_4079"})()] * 4,
                                           diagnostic=False)
    assert "skip_zero_advantage_segments" in (target / "resum_training.py").read_text()
