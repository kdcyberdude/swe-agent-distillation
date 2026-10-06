"""CPU-only reference for IMPORTANCE_V1; never authorizes an optimizer step.

Input is a six-episode, original-context token ledger. Evidence hashes are
required linkage fields, not cryptographic verification performed here.
"""

import hashlib
import math
from pathlib import Path
import re

CONTRACT_SHA256 = "bda6407d9d4932acb74ccca2f1219ea86c5d1fa249b31f248ff2cee658737634"
CONTRACT_PATH = Path(__file__).resolve().parents[1] / "configs/importance_surrogate_v1.json"

K = 6
EPSILON = 0.2
MAX_ABS_LOG_RATIO = math.log(2)
MAX_OUTSIDE_FRACTION = 0.1
TRAINABLE_ROLES = frozenset({"actor"})
MASKED_ROLES = frozenset({"prompt", "tool", "summary_copy", "summary_generated"})
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value, name):
    _require(isinstance(value, str) and _SHA.fullmatch(value), name)


def _finite_logprob(value, name):
    _require(type(value) in (int, float) and math.isfinite(value) and value <= 0, name)


def _normalized_ess(log_ratios):
    """Unclamped descriptive token ESS, invariant to a common log-weight offset."""
    largest = max(log_ratios)
    scaled = [math.exp(value - largest) for value in log_ratios]
    total = sum(scaled)
    return total * total / (len(scaled) * sum(value * value for value in scaled))


def evaluate(group):
    """Validate a prospective group and calculate its detached-behavior surrogate.

    ``ratio_screen_pass`` covers only supplied synthetic rows; this function
    never verifies evidence content or admits an optimizer. Malformed inputs
    raise ValueError. No input is mutated.
    """
    _require(isinstance(group, dict) and group.get("schema_version") == 1, "schema_version")
    _require(hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest() == CONTRACT_SHA256,
             "local contract bytes changed")
    _require(group.get("contract_sha256") == CONTRACT_SHA256, "contract_sha256")
    _require(group.get("task_number") == 5 and group.get("instance_id") == "fastapi_14301", "task identity")
    _require(group.get("group_size") == K and type(group.get("group_size")) is int, "group size")
    _require(group.get("selective_retry_count") == 0 and type(group.get("selective_retry_count")) is int, "selective retries")
    _require(group.get("same_incident_equivalent_initial_states") is True, "initial states")
    behavior = group.get("behavior_policy_version")
    target = group.get("target_policy_version")
    _require(isinstance(behavior, str) and bool(behavior) and isinstance(target, str)
             and bool(target) and behavior != target, "distinct policy identities")
    for name in ("capture_sha256", "behavior_density_attestation_sha256",
                 "target_context_attestation_sha256"):
        _sha(group.get(name), name)
    _require(group.get("sampling") == {"temperature": 1, "top_p": 1, "top_k": 0,
                                      "min_p": 0, "penalties": False, "forced_trace": False,
                                      "raw_equals_sample_probability": True}, "sampling density")
    episodes = group.get("episodes")
    _require(isinstance(episodes, list) and len(episodes) == K, "six episodes")
    ids = set()
    rewards = []
    token_rows = []
    for episode in episodes:
        _require(isinstance(episode, dict), "episode")
        rollout_id = episode.get("rollout_id")
        _require(isinstance(rollout_id, str) and bool(rollout_id) and rollout_id not in ids,
                 "unique rollout_id")
        ids.add(rollout_id)
        _require(episode.get("behavior_policy_version") == behavior, "episode policy")
        _sha(episode.get("reset_receipt_sha256"), "reset receipt")
        _sha(episode.get("grader_receipt_sha256"), "grader receipt")
        reward = episode.get("reward")
        _require(type(reward) is bool, "resolved Boolean reward")
        rewards.append(float(reward))
        segments = episode.get("segments")
        _require(isinstance(segments, list) and bool(segments), "segments")
        rows = []
        segment_ids = set()
        for segment in segments:
            _require(isinstance(segment, dict), "segment")
            segment_id = segment.get("segment_id")
            _require(isinstance(segment_id, str) and bool(segment_id) and segment_id not in segment_ids,
                     "unique segment_id")
            segment_ids.add(segment_id)
            _sha(segment.get("original_context_sha256"), "original context")
            _sha(segment.get("token_capture_sha256"), "token capture")
            tokens = segment.get("tokens")
            _require(isinstance(tokens, list) and bool(tokens), "segment tokens")
            for token in tokens:
                _require(isinstance(token, dict), "token")
                token_id, role, mask = token.get("token_id"), token.get("role"), token.get("action_mask")
                _require(type(token_id) is int and token_id >= 0, "token_id")
                _require(isinstance(role, str) and role in TRAINABLE_ROLES | MASKED_ROLES, "token role")
                _require(type(mask) is bool and mask == (role in TRAINABLE_ROLES), "action mask")
                b, p = token.get("behavior_sample_logprob"), token.get("target_logprob")
                raw = token.get("raw_model_logprob")
                if mask:
                    _finite_logprob(b, "actual sampled-token behavior support/logprob")
                    _finite_logprob(raw, "raw model logprob")
                    _require(abs(raw - b) <= 1e-6, "neutral sampler raw/sample mismatch")
                    _finite_logprob(p, "target support/logprob")
                    rows.append((p - b, b, p))
                else:
                    _require(b is None and p is None and raw is None, "masked token scores")
        _require(bool(rows), "episode has no trainable action")
        token_rows.append(rows)
    mean = sum(rewards) / K
    variance = sum((r - mean) ** 2 for r in rewards) / K
    std = math.sqrt(variance)
    advantages = [(r - mean) / std if std else 0.0 for r in rewards]
    diagnostics = []
    loss = 0.0
    reasons = []
    for i, (rows, advantage) in enumerate(zip(token_rows, advantages)):
        ratios = []
        log_ratios = []
        outside = 0
        clipped_gradient = 0
        log_ratio_sum = 0.0
        episode_loss = 0.0
        for log_ratio, _, _ in rows:
            _require(math.isfinite(log_ratio), "finite log ratio")
            ratio = math.exp(max(-20.0, min(20.0, log_ratio)))
            clipped = max(1 - EPSILON, min(1 + EPSILON, ratio))
            episode_loss -= min(ratio * advantage, clipped * advantage) / len(rows)
            ratios.append(ratio)
            log_ratios.append(log_ratio)
            log_ratio_sum += log_ratio
            _require(math.isfinite(log_ratio_sum), "finite episode log-ratio sum")
            if ratio < 1 - EPSILON or ratio > 1 + EPSILON:
                outside += 1
            if (advantage > 0 and ratio > 1 + EPSILON) or (advantage < 0 and ratio < 1 - EPSILON):
                clipped_gradient += 1
            if abs(log_ratio) > MAX_ABS_LOG_RATIO:
                reasons.append(f"episode {i}: absolute log ratio exceeds ln 2")
        outside_fraction = outside / len(rows)
        if outside_fraction > MAX_OUTSIDE_FRACTION:
            reasons.append(f"episode {i}: outside-clip fraction exceeds 0.1")
        ratio_sum = sum(ratios)
        diagnostics.append({"rollout_id": episodes[i]["rollout_id"], "advantage": advantage,
                            "action_count": len(rows), "episode_loss": episode_loss,
                            "ratio_min": min(ratios), "ratio_max": max(ratios),
                            "ratio_mean": ratio_sum / len(rows), "log_ratio_sum": log_ratio_sum,
                            "outside_clip_count": outside, "outside_clip_fraction": outside_fraction,
                            "clipped_gradient_count": clipped_gradient,
                            "normalized_token_ess_descriptive": _normalized_ess(log_ratios)})
        loss += episode_loss / K
    return {"loss": loss, "zero_variance_no_update": variance == 0,
            "ratio_screen_pass": variance > 0 and not reasons, "optimizer_admitted": False,
            "rejection_reasons": reasons,
            "reward_mean": mean, "reward_population_variance": variance,
            "episodes": diagnostics, "action_count": sum(len(rows) for rows in token_rows),
            "kl_coefficient": 0, "behavior_sample_logprobs_detached_by_contract": True}
