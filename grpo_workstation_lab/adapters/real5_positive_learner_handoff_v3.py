"""CPU consistency handoff; live learner admission awaits independent raw review."""

import hashlib
import json
import os
from pathlib import Path

import real5_positive_learner_handoff_v2 as prior

OUTPUT_NAME = prior.OUTPUT_NAME
PROOF_NAME = prior.PROOF_NAME


def build_consistency(group_path: Path, *, source_sha256: str, attestations: dict,
                      parent_manifest_path: Path, parent_manifest_sha256: str):
    records, proof = prior.build_positive(
        group_path, source_sha256=source_sha256, attestations=attestations,
        parent_manifest_path=parent_manifest_path,
        parent_manifest_sha256=parent_manifest_sha256)
    proof.update(kind="real5_positive_learner_handoff_v3",
                 learner_compatible=False, optimizer_admission=False,
                 optimizer_step_allowed=False, scheduler_step_allowed=False,
                 policy_version_step_allowed=False,
                 independent_update_launch_authorized=False,
                 next_action="parent_freeze_raw_evidence_then_independent_review")
    return records, proof


def write_consistency(output_dir: Path, records: list[dict], proof: dict):
    if (proof.get("kind") != "real5_positive_learner_handoff_v3" or
            any(proof.get(key) is not False for key in
                ("learner_compatible", "optimizer_admission", "optimizer_step_allowed",
                 "scheduler_step_allowed", "policy_version_step_allowed",
                 "independent_update_launch_authorized"))):
        raise ValueError("v3 consistency output cannot admit a learner")
    payload = prior.prior._bytes(records)
    if (hashlib.sha256(payload).hexdigest() != proof.get("output_sha256") or
            any(prior._sha(path) != digest for path, digest in proof["source_hashes"].items())):
        raise ValueError("v3 payload or evidence changed")
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=False)
    for name, data in ((OUTPUT_NAME, payload),
                       (PROOF_NAME, (json.dumps(proof, indent=2, allow_nan=False) + "\n").encode())):
        fd = os.open(output_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
