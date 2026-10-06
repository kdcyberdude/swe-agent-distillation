"""CPU math and schedule check for the stacked zero-advantage candidate."""

import hashlib
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ONE_TASK_PATCH = Path(__file__).with_name("resum_train_step_one_task_diagnostic_candidate.patch")
SKIP_PATCH = Path(__file__).with_name("resum_train_step_skip_zero_advantage_candidate.patch")
SOURCE_SHA256 = "b19f10d4da1818cac906b89b5da9df3cac9cc8c5e77c07762f7f85a7179b05bd"


def load_candidate(directory):
    source = ROOT / "benchmarks/resum_training.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SOURCE_SHA256
    target = Path(directory) / "benchmarks/resum_training.py"
    target.parent.mkdir()
    target.write_bytes(source.read_bytes())
    for candidate in (ONE_TASK_PATCH, SKIP_PATCH):
        subprocess.run(["patch", "-s", "-p1", "-d", directory, "-i", str(candidate)], check=True)
    spec = importlib.util.spec_from_file_location("resum_training_skip_candidate", target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, target


def make_rollout(module, task, number, reward, lengths):
    segments = tuple(module.Segment(tuple(range(length)),
                                    (False,) + (True,) * (length - 1),
                                    (None,) + (-1.0,) * (length - 1), index)
                     for index, length in enumerate(lengths))
    return module.Rollout(task, str(number), "base", "gemma-4-31b-it", "bf16",
                          "base", "a" * 64, float(reward), "grader:test", segments)


def summed_gradient(module, rollouts, schedule, advantages, denominators, interval_count):
    import torch

    theta = torch.tensor(1.0, requires_grad=True)
    losses = []
    for rank_schedule in schedule:
        for rollout, segment, advantage, _ in rank_schedule:
            key = (rollout.task_id, rollout.rollout_id, segment.resum_segment_index)
            # Use the production clipped loss and full-batch denominators.
            # FSDP's rank average cancels its explicit world-size multiplier.
            new = theta * torch.ones(segment.action_count) * 0.01
            old = torch.zeros_like(new)
            losses.append(module.clipped_grpo_loss(new, old, advantage,
                                                   clip_epsilon=0.2) /
                          (denominators[key] * interval_count))
    torch.stack(losses).sum().backward()
    return theta.grad.item()


def main():
    with tempfile.TemporaryDirectory(prefix="resum-skip-zero-candidate-") as directory:
        module, target = load_candidate(directory)
        rollouts = [
            make_rollout(module, "mixed", 0, 1, [9, 3]),
            make_rollout(module, "mixed", 1, 0, [6]),
            make_rollout(module, "mixed", 2, 1, [5]),
            make_rollout(module, "mixed", 3, 0, [7]),
            *(make_rollout(module, "all-success", i, 1, [8, 4]) for i in range(4)),
        ]
        advantages = module.rollout_advantages(rollouts)
        active = [r for r in rollouts if advantages[(r.task_id, r.rollout_id)] != 0]
        assert len(active) == 4 and len(rollouts) == 8
        full_denominators, full_interval_count = module.compaction_denominators(rollouts)
        assert full_interval_count > module.compaction_denominators(active)[1]
        before = [module.segment_schedule(rollouts, advantages, rank=i, world_size=3)
                  for i in range(3)]
        after = [module.segment_schedule(active, advantages, rank=i, world_size=3,
                                         shortest_padding=True) for i in range(3)]
        assert summed_gradient(module, rollouts, before, advantages,
                               full_denominators, full_interval_count) == \
               summed_gradient(module, rollouts, after, advantages,
                               full_denominators, full_interval_count)
        assert sum(is_real for rank_schedule in after for *_, is_real in rank_schedule) == 5
        padding = [segment for rank_schedule in after for _, segment, _, is_real in rank_schedule
                   if not is_real]
        assert padding and all(len(segment.input_ids) == 3 for segment in padding)
        assert all(len(rank_schedule) == 2 for rank_schedule in after)

        patched = target.read_text()
        assert "compaction_denominators(rollouts)" in patched
        assert "segment_schedule(train_rollouts, advantages" in patched
        assert '"original_call_count": call_count' in patched
        assert '"trained_call_count": trained_call_count' in patched
        help_text = subprocess.run([sys.executable, str(target), "train-step", "--help"],
                                   check=True, capture_output=True, text=True).stdout
        assert "--skip-zero-advantage-segments" in help_text
    print("Zero-advantage schedule and gradient weighting checks passed")


if __name__ == "__main__":
    main()
