"""Versioned positive #5 learner handoff from independently reviewed live receipts.

This checks receipt bytes and declared measurements; it cannot itself prove the
physical origin of a receipt. Existing dry-run v1 and frozen v3 verdict stay as-is.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path


import real5_binary_learner_handoff_v1 as prior

K = 6
KINDS = ("identity", "parity", "backward", "resources")
OUTPUT_NAME = prior.OUTPUT_NAME
PROOF_NAME = prior.PROOF_NAME


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(value):
    _require(isinstance(value, str) and len(value) == 64 and
             all(c in "0123456789abcdef" for c in value), "SHA256 missing")
    return value


def _load_attestations(index, *, group_sha, prepared_sha, source_sha):
    _require(isinstance(index, dict) and set(index) == set(KINDS), "four live attestation links required")
    receipts, hashes = {}, {}
    for kind in KINDS:
        link = index[kind]
        _require(isinstance(link, dict) and set(link) == {"path", "sha256"}, f"{kind} link")
        path = Path(link["path"]).resolve(strict=True)
        expected = _digest(link["sha256"])
        _require(_sha(path) == expected, f"{kind} bytes changed")
        receipt = json.loads(path.read_text())
        _require(isinstance(receipt, dict) and receipt.get("schema_version") == 2 and
                 receipt.get("kind") == f"real5_{kind}_live_v2" and receipt.get("status") == "pass" and
                 receipt.get("origin") == "live_observation" and receipt.get("synthetic") is False and
                 receipt.get("group_sha256") == group_sha and
                 receipt.get("prepared_sha256") == prepared_sha and
                 receipt.get("source_model_sha256") == source_sha and
                 receipt.get("independent_review_status") == "pass" and
                 _digest(receipt.get("independent_review_sha256")), f"{kind} live receipt linkage")
        review_path = Path(receipt.get("independent_review_path", "")).resolve(strict=True)
        review_sha = _digest(receipt["independent_review_sha256"])
        _require(review_path != path and _sha(review_path) == review_sha,
                 f"{kind} independent review bytes changed")
        review = json.loads(review_path.read_text())
        _require(review.get("status") == "pass" and review.get("kind") == kind and
                 review.get("group_sha256") == group_sha and
                 review.get("prepared_sha256") == prepared_sha and
                 review.get("synthetic") is False, f"{kind} independent review scope")
        receipts[kind], hashes[str(path)] = receipt, expected
        hashes[str(review_path)] = review_sha
    return receipts, hashes


def build_positive(group_path: Path, *, source_sha256: str, attestations: dict,
                   parent_manifest_path: Path, parent_manifest_sha256: str):
    """Return learner-schema records and a positive artifact gate only on full links."""
    records, dry = prior.build_dry_run(group_path, source_sha256=source_sha256)
    _require(len(records) == K and dry["reward_variance"] > 0 and
             dry["binary_gradient_signal_present"] is True and
             dry["learner_short_context_shape_ok"] is True and
             dry["zero_variance"] is False, "real six-episode update signal/shape absent")
    group = json.loads(Path(group_path).read_text())
    parent_manifest_path = Path(parent_manifest_path).resolve(strict=True)
    parent_manifest_sha256 = _digest(parent_manifest_sha256)
    _require(_sha(parent_manifest_path) == parent_manifest_sha256,
             "parent manifest bytes changed")
    parent_manifest = json.loads(parent_manifest_path.read_text())
    _require(parent_manifest.get("kind") == "real5_positive_handoff_parent_manifest_v2" and
             parent_manifest.get("status") == "frozen" and
             parent_manifest.get("synthetic") is False and
             parent_manifest.get("task_number") == 5 and
             parent_manifest.get("group_path") == str(Path(group_path).resolve()) and
             parent_manifest.get("group_sha256") == dry["binary_bridge_group_sha256"] and
             parent_manifest.get("prepared_sha256") == dry["output_sha256"] and
             parent_manifest.get("source_model_sha256") == source_sha256 and
             parent_manifest.get("attestations") == attestations and
             parent_manifest.get("independent_review_status") == "pass" and
             parent_manifest.get("gpu_update_launch_authorized") is False,
             "parent frozen manifest or review linkage missing")
    receipts, evidence_hashes = _load_attestations(
        attestations, group_sha=dry["binary_bridge_group_sha256"],
        prepared_sha=dry["output_sha256"], source_sha=source_sha256)
    identity = receipts["identity"]
    rollout_ids = [row["rollout_id"] for row in records]
    _require(identity.get("task_number") == 5 and identity.get("instance_id") == "fastapi_14301" and
             identity.get("snapshot_sha256") == group.get("snapshot_sha256") and
             identity.get("server_config_sha256") == group.get("server_config_sha256") and
             identity.get("policy_version") == "base" and
             identity.get("policy_checkpoint") == records[0]["policy_checkpoint"] and
             identity.get("rollout_ids") == rollout_ids and
             identity.get("grader_version") == group["attempts"][0].get("grader_version") and
             identity.get("grader_image_id") == group["attempts"][0].get("grader_image_id") and
             identity.get("loaded_bytes_verified") is True and
             identity.get("model_file_full_hash_verified") is True and
             identity.get("sampler_density_verified") is True and
             identity.get("stop_tokens_accounted") is True and
             identity.get("capture_complete") is True and
             identity.get("no_selective_retry") is True and
             identity.get("adapter_request") is None and
             _digest(identity.get("resident_readout_sha256")) and
             isinstance(identity.get("workers"), list) and len(identity["workers"]) == 3 and
             len({w.get("gpu_uuid") for w in identity["workers"]}) == 3 and
             all(w.get("pid", 0) > 0 and w.get("start_ticks", 0) > 0 and
                 w.get("cgroup") for w in identity["workers"]),
             "actual policy/model/snapshot/verifier identity incomplete")
    parity = receipts["parity"]
    expected_segments = []
    for row in records:
        for ordinal, segment in enumerate(row["segments"]):
            expected_segments.append((row["rollout_id"], ordinal,
                                      hashlib.sha256(json.dumps(segment, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest(),
                                      sum(segment["action_mask"])))
    observed_segments = parity.get("segments")
    _require(parity.get("effective_weight_parity_pass") is True and
             parity.get("attention_correctness_pass") is True and
             isinstance(observed_segments, list) and len(observed_segments) == len(expected_segments),
             "all-action parity evidence missing")
    for expected, segment in zip(expected_segments, observed_segments):
        _require((segment.get("rollout_id"), segment.get("ordinal"),
                  segment.get("segment_sha256"), segment.get("action_count")) == expected,
                 "parity segment context/ID/mask linkage differs")
        ranks = segment.get("ranks")
        _require(isinstance(ranks, list) and len(ranks) == K and
                 {r.get("rank") for r in ranks} == set(range(K)), "six parity ranks missing")
        for rank in ranks:
            _require(rank.get("evaluated_action_count") == expected[3] and
                     all(type(rank.get(key)) in (float, int) and math.isfinite(rank[key]) and
                         0 <= rank[key] <= limit for key, limit in
                         (("mean_abs_delta", .02), ("max_abs_delta", .10),
                          ("suffix_mean_abs_delta", .02), ("suffix_max_abs_delta", .10))),
                     "all-token parity/suffix gate failed")
    backward = receipts["backward"]
    rows = backward.get("ranks")
    _require(backward.get("max_segment_tokens_qualified", 0) >= dry["longest_segment_tokens"] and
             backward.get("original_context") is True and
             isinstance(rows, list) and len(rows) == K and
             {r.get("rank") for r in rows} == set(range(K)) and
             all(r.get("frozen_base_gradients_none") is True and
                 type(r.get("q_grad_norm")) in (int, float) and math.isfinite(r["q_grad_norm"]) and
                 r["q_grad_norm"] >= 0 and type(r.get("v_grad_norm")) in (int, float) and
                 math.isfinite(r["v_grad_norm"]) and r["v_grad_norm"] >= 0 for r in rows) and
             all(type(backward.get(key)) in (int, float) and math.isfinite(backward[key]) and
                 backward[key] > 0 for key in ("global_q_grad_norm", "global_v_grad_norm")),
             "natural-context backward/gradient gate failed")
    resources = receipts["resources"]
    gpu_rows = resources.get("gpus")
    _require(resources.get("lease_reconciled") is True and
             resources.get("zero_host_swap") is True and
             resources.get("no_concurrent_service") is True and
             isinstance(gpu_rows, list) and len(gpu_rows) == K and
             {r.get("rank") for r in gpu_rows} == set(range(K)) and
             len({r.get("gpu_uuid") for r in gpu_rows}) == K and
             all(type(r.get("minimum_physical_free_gib")) in (int, float) and
                 math.isfinite(r["minimum_physical_free_gib"]) and
                 r["minimum_physical_free_gib"] >= 2 for r in gpu_rows),
             "resource/lease gate failed")
    # Recheck mutable source and receipt files after all parsing.
    all_hashes = {**dry["source_hashes"], **evidence_hashes,
                  str(parent_manifest_path): parent_manifest_sha256}
    _require(all(_sha(path) == digest for path, digest in all_hashes.items()),
             "source/evidence changed during positive handoff")
    proof = {**dry, "schema_version": 1, "kind": "real5_positive_learner_handoff_v2",
             "source_hashes": all_hashes, "evidence_receipt_sha256": evidence_hashes,
             "learner_compatible": True, "optimizer_admission": True,
             "optimizer_step_allowed": True, "scheduler_step_allowed": True,
             "policy_version_step_allowed": True,
             "independent_update_launch_authorized": False,
             "next_action": "independent_update_prelaunch_review"}
    return records, proof


def write_positive(output_dir: Path, records: list[dict], proof: dict):
    """Publish two fresh files; never overwrite an existing handoff."""
    payload = prior._bytes(records)
    _require(proof.get("kind") == "real5_positive_learner_handoff_v2" and
             proof.get("independent_update_launch_authorized") is False and
             hashlib.sha256(payload).hexdigest() == proof.get("output_sha256") and
             all(_sha(path) == digest for path, digest in proof["source_hashes"].items()),
             "positive proof or evidence changed")
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=False)
    for name, data in ((OUTPUT_NAME, payload),
                       (PROOF_NAME, (json.dumps(proof, indent=2, allow_nan=False) + "\n").encode())):
        fd = os.open(output_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
