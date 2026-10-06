"""CPU checks for the staged real train-step old-logprob parity audit."""

import hashlib
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[2]
PATCHES = (
    "resum_train_step_one_task_diagnostic_candidate.patch",
    "resum_train_step_skip_zero_advantage_candidate.patch",
    "resum_train_step_parity_coverage_candidate.patch",
)
SOURCE_SHA256 = "b19f10d4da1818cac906b89b5da9df3cac9cc8c5e77c07762f7f85a7179b05bd"


def load_candidate(directory):
    source = ROOT / "benchmarks/resum_training.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SOURCE_SHA256
    target = Path(directory) / "benchmarks/resum_training.py"
    target.parent.mkdir()
    target.write_bytes(source.read_bytes())
    for name in PATCHES:
        subprocess.run(["patch", "-s", "-p1", "-d", directory,
                        "-i", str(Path(__file__).with_name(name))], check=True)
    spec = importlib.util.spec_from_file_location("resum_training_parity_candidate", target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def rollout(module, number, lengths, indices):
    segments = tuple(module.Segment(tuple(range(length)),
                                    (False,) + (True,) * (length - 1),
                                    (None,) + (0.0,) * (length - 1), index)
                     for length, index in zip(lengths, indices))
    return SimpleNamespace(task_id="task", rollout_id=str(number), segments=segments)


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.lm_head = None
        self.config = SimpleNamespace(final_logit_softcapping=None)

    def forward(self, ids):
        self.calls.append(ids.shape[1])
        return torch.zeros((1, ids.shape[1], 1))


def audit(module, rollouts, deltas):
    policy = Policy()
    policy.train()
    module.selected_logprobs = lambda hidden, head, ids, positions, **kwargs: torch.as_tensor(
        deltas[len(ids)], dtype=torch.float32).expand(len(positions))
    return policy, lambda: module.audit_old_logprobs(
        policy, rollouts, device="cpu", chunk_size=8, mean_limit=0.1, max_limit=0.5)


def main():
    with tempfile.TemporaryDirectory(prefix="resum-parity-candidate-") as directory:
        module = load_candidate(directory)
        rollouts = [rollout(module, 0, [10, 40], [0, 1]),
                    rollout(module, 1, [5, 50], [0, 0])]
        policy, run = audit(module, rollouts, {5: 0.02, 50: 0.03, 40: 0.04})
        result = run()
        assert policy.calls == [5, 50, 40]
        assert policy.training

        # A single bad token still trips the existing maximum tolerance.
        policy, run = audit(module, rollouts,
                            {5: 0.0, 50: 0.0, 40: [0.6] + [0.0] * 31})
        try:
            run()
        except RuntimeError:
            pass
        else:
            raise AssertionError("Maximum drift passed")
        assert policy.calls == [5, 50, 40]
        assert result["sample_count"] == 3
        assert [sample["sequence_tokens"] for sample in result["samples"]] == [5, 50, 40]
        assert [sample["resum_segment_index"] for sample in result["samples"]] == [0, 0, 1]
        assert [sample["selected_tokens"] for sample in result["samples"]] == [4, 32, 32]
        assert result["selected_tokens"] == 68
        assert abs(result["mean_abs_logprob_delta"] - (4 * .02 + 32 * .03 + 32 * .04) / 68) < 1e-6
        assert abs(result["max_abs_logprob_delta"] - .04) < 1e-6

        # One segment can fill every role; no duplicate forward is needed.
        policy, run = audit(module, [rollout(module, 2, [7], [1])], {7: 0.01})
        assert run()["sample_count"] == 1
        assert policy.calls == [7]

        # A post-compaction mean failure cannot be hidden by the aggregate.
        policy, run = audit(module, rollouts, {5: 0.0, 50: 0.0, 40: 0.2})
        try:
            run()
        except RuntimeError as exc:
            assert "drift exceeds limits" in str(exc)
        else:
            raise AssertionError("Post-compaction drift passed")
        assert policy.calls == [5, 50, 40]
        assert policy.training

        # A peer failure is voted on only after every rank's audit forwards.
        policy, run = audit(module, rollouts, {5: 0.0, 50: 0.0, 40: 0.0})
        dist = torch.distributed
        original_available, original_initialized, original_reduce = (
            dist.is_available, dist.is_initialized, dist.all_reduce)
        try:
            dist.is_available = lambda: True
            dist.is_initialized = lambda: True

            def peer_vote(value, op):
                assert policy.calls == [5, 50, 40]
                assert op == dist.ReduceOp.MAX
                value.fill_(1)

            dist.all_reduce = peer_vote
            try:
                run()
            except RuntimeError:
                pass
            else:
                raise AssertionError("Peer parity failure passed")
        finally:
            dist.is_available, dist.is_initialized, dist.all_reduce = (
                original_available, original_initialized, original_reduce)
    print("Parity coverage, thresholds, deduplication and collective vote checks passed")


if __name__ == "__main__":
    main()
