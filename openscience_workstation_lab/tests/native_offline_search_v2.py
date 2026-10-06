"""Offline search diagnostic with cleanup bound to the original container ID."""

from pathlib import Path
import shutil

import native_offline_search_v1 as prior

probe = prior.prior
PROPOSAL = probe.LAB / "configs/native_offline_search_v2_proposal.json"


def reconcile(root, receipt, name, marker, *, launch_confirmed):
    try:
        owned = prior.inspect_owned(name, marker, root)
        if owned is None:
            receipt["cleanup"]["named_container_absent"] = True
            if not launch_confirmed:
                raise RuntimeError("Ambiguous launch needs parent name recheck after unit exit")
            return
        container_id, proof = owned
        expected = receipt.get("container_id")
        if expected is not None and expected != container_id:
            raise RuntimeError("Original container ID changed after launch")
        if launch_confirmed and expected is None:
            raise RuntimeError("Confirmed launch has no saved original container ID")
        receipt["cleanup"]["ownership_proof"] = proof
        probe.checked(["docker", "rm", "-f", container_id], timeout=20)
        receipt["cleanup"]["container_removed"] = True
        receipt["container_id"] = container_id
        if prior.inspect_owned(name, marker, root) is not None:
            raise RuntimeError("Attempted name remains after exact-ID removal")
        receipt["cleanup"]["named_container_absent"] = True
    except BaseException as exc:
        receipt["unresolved_container"] = {"name": name, "marker": marker,
            "original_id": receipt.get("container_id"), "reason": str(exc)}
        receipt["status"] = "fail"


def snapshot(root):
    result = prior.snapshot(root)
    source = Path(__file__)
    target = root / "source_snapshot_v11" / source.name
    shutil.copyfile(source, target)
    target.chmod(0o400)
    if probe.sha256(target) != probe.sha256(source):
        raise RuntimeError("Diagnostic2 source changed during snapshot")
    result[str(source)] = {"sha256": probe.sha256(source), "snapshot": str(target)}
    return result


probe.PROPOSAL_PATH = PROPOSAL
probe.reconcile_attempt = reconcile
probe.snapshot_sources = snapshot

if __name__ == "__main__":
    probe.main()
