"""CPU-only checks for the unapplied one-task diagnostic train-step patch."""

import hashlib
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).with_name("resum_train_step_one_task_diagnostic_candidate.patch")
SOURCE_SHA256 = "b19f10d4da1818cac906b89b5da9df3cac9cc8c5e77c07762f7f85a7179b05bd"


def load_candidate(directory):
    source = ROOT / "benchmarks/resum_training.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SOURCE_SHA256
    target = Path(directory) / "benchmarks/resum_training.py"
    target.parent.mkdir()
    target.write_bytes(source.read_bytes())
    subprocess.run(["patch", "-s", "-p1", "-d", directory, "-i", str(PATCH)], check=True)
    spec = importlib.util.spec_from_file_location("resum_training_one_task_candidate", target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, target


def rollout(task_id, rollout_id, segment_indices):
    return SimpleNamespace(task_id=task_id, rollout_id=rollout_id,
                           segments=tuple(SimpleNamespace(resum_segment_index=i)
                                          for i in segment_indices))


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Invalid task group was accepted")


def main():
    with tempfile.TemporaryDirectory(prefix="resum-one-task-candidate-") as directory:
        module, target = load_candidate(directory)
        one_task = [rollout("task-a", f"seed-{i}", [0]) for i in range(4)]
        rejects(lambda: module._train_task_group_metadata(one_task, diagnostic=False))
        metadata = module._train_task_group_metadata(one_task, diagnostic=True)
        assert metadata == {"task_groups": 1, "diagnostic_only": True,
                            "discard_adapter_after_smoke": True,
                            "full_update_restart_from_base": True,
                            "compaction_count": 0,
                            "segmented_resum_validation": "not_exercised"}
        assert module._train_task_group_metadata(
            [*one_task[:3], rollout("task-a", "seed-3", [0, 1, 2])],
            diagnostic=True)["compaction_count"] == 2
        rejects(lambda: module._train_task_group_metadata(one_task[:3], diagnostic=True))
        rejects(lambda: module._train_task_group_metadata(
            [*one_task[:3], rollout("task-b", "seed-3", [0])], diagnostic=True))
        four_tasks = [rollout(f"task-{i}", f"seed-{j}", [0])
                      for i in range(4) for j in range(4)]
        assert module._train_task_group_metadata(four_tasks, diagnostic=False) == {
            "task_groups": 4, "diagnostic_only": False}

        help_text = subprocess.run([sys.executable, str(target), "train-step", "--help"],
                                   check=True, capture_output=True, text=True).stdout
        assert "--diagnostic-one-task-group" in help_text
        patched = target.read_text()
        assert "expected_group_size=4" in patched
        assert "No mixed-reward group" in patched
        assert "**task_group_metadata" in patched
        assert "Diagnostic smoke adapter must be discarded" in patched
        assert "One-task diagnostic must start from the base policy" in patched
    print("One-task diagnostic CPU checks passed")


if __name__ == "__main__":
    main()
