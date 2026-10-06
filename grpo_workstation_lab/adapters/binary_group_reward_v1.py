"""CPU-only primary ReSum reward accounting for one verified K=6 task group.

Input rows contain a complete runner ``result`` and that attempt's training
``segments``. This helper does not attest reset, model, token, or GPU provenance;
those remain separate gates before a learner may consume its output.
"""

from __future__ import annotations

import math


GROUP_SIZE = 6


def _identity(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {name}")
    return value


def _reward(result: dict) -> float:
    if result.get("status") != "complete":
        raise ValueError("incomplete episode cannot receive a task reward")
    verification = result.get("verification")
    if not isinstance(verification, dict) or type(verification.get("resolved")) is not bool:
        raise ValueError("completed verifier Boolean is missing")
    _identity(result.get("grader_version"), "grader_version")
    _identity(result.get("grader_image_id"), "grader_image_id")
    stage = verification.get("failure_stage")
    exit_code = verification.get("pytest_exit_code")
    if verification["resolved"]:
        if stage is not None or type(exit_code) is not int or exit_code != 0:
            raise ValueError("success contradicts verifier completion")
        return 1.0
    if stage == "agent_patch_apply" and exit_code is None:
        return 0.0
    if stage == "pytest" and type(exit_code) is int and exit_code == 1:
        return 0.0
    raise ValueError("failure is incomplete or may be infrastructure-related")


def score_group(attempts: list[dict]) -> dict:
    """Normalize binary episode rewards, then assign action-weighted segments.

    Each row: ``{"result": runner_result, "segments": [{"action_count": n}, ...]}``.
    ``action_count`` counts original trainable action tokens only. Segment weights
    sum to 1/6 per episode, irrespective of its number of segments. An optimizer
    must skip both its parameter and scheduler steps when ``update_allowed`` is
    false; this function performs neither step.
    """
    if not isinstance(attempts, list) or len(attempts) != GROUP_SIZE:
        raise ValueError("exactly six attempts are required")
    ids = set()
    group_keys = set()
    rewards = []
    counts = []
    for attempt in attempts:
        if not isinstance(attempt, dict) or not isinstance(attempt.get("result"), dict):
            raise ValueError("attempt needs a runner result")
        result = attempt["result"]
        attempt_id = _identity(result.get("rollout_id"), "rollout_id")
        if attempt_id in ids:
            raise ValueError("duplicate attempt identity")
        ids.add(attempt_id)
        group_keys.add((_identity(result.get("instance_id"), "instance_id"),
                        _identity(result.get("snapshot_head"), "snapshot_head"),
                        _identity(result.get("policy_version"), "policy_version"),
                        _identity(result.get("policy_checkpoint"), "policy_checkpoint"),
                        _identity(result.get("grader_version"), "grader_version"),
                        _identity(result.get("grader_image_id"), "grader_image_id")))
        rewards.append(_reward(result))
        segments = attempt.get("segments")
        if not isinstance(segments, list) or not segments:
            raise ValueError("attempt needs nonempty training segments")
        action_counts = [segment.get("action_count") if isinstance(segment, dict) else None
                         for segment in segments]
        if any(type(n) is not int or n <= 0 for n in action_counts):
            raise ValueError("each segment needs a positive integer action_count")
        counts.append(action_counts)
    if len(group_keys) != 1:
        raise ValueError("task, snapshot, policy, checkpoint, or grader drift within group")
    mean = sum(rewards) / GROUP_SIZE
    variance = sum((reward - mean) ** 2 for reward in rewards) / GROUP_SIZE
    std = math.sqrt(variance)
    zero_variance = variance == 0.0
    scored = []
    for attempt, reward, action_counts in zip(attempts, rewards, counts):
        advantage = 0.0 if zero_variance else (reward - mean) / std
        total = sum(action_counts)
        scored.append({"rollout_id": attempt["result"]["rollout_id"],
                       "reward": reward, "advantage": advantage,
                       "segments": [{"advantage": advantage,
                                     "weight": count / (GROUP_SIZE * total)}
                                    for count in action_counts]})
    task_id, snapshot_head, policy_version, policy_checkpoint, grader_version, grader_image_id = next(iter(group_keys))
    return {"task_id": task_id, "snapshot_head": snapshot_head,
            "policy_version": policy_version, "policy_checkpoint": policy_checkpoint,
            "reward_source": f"grader:{grader_version}:{grader_image_id}:binary_resolved_v1",
            "group_size": GROUP_SIZE, "reward_mean": mean,
            "reward_population_std": std, "zero_variance": zero_variance,
            "update_allowed": not zero_variance, "attempts": scored}
