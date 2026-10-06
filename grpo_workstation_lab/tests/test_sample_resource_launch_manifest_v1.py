"""CPU-only telemetry manifest binding tests; no systemd or GPU calls."""

import hashlib
import json
from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "orchestration"))
import sample_resource as telemetry


def manifests(tmp_path, *, legacy=False):
    folder = tmp_path / "experiments" / "BOUND"
    folder.mkdir(parents=True)
    controlled_request = {"physical_gpu_indices": [0, 1], "timeout_seconds_max": 1200}
    if legacy:
        controlled_request.update(gpu_uuids=["GPU-a", "GPU-b"], timeout_seconds=900)
    controlled = {"id": "BOUND", "resource_request": controlled_request}
    (folder / "manifest.json").write_text(json.dumps(controlled))
    launch = {
        "id": "BOUND",
        "controlled_manifest_sha256": hashlib.sha256(
            (folder / "manifest.json").read_bytes()).hexdigest(),
        "resource_request": {
            "artifact_root": str(folder),
            "physical_gpu_indices": [0, 1],
            "gpu_uuids": ["GPU-a", "GPU-b"],
            "timeout_seconds": 900,
        },
    }
    (folder / "launch_manifest.json").write_text(json.dumps(launch))
    return folder, controlled, launch


def test_legacy_fields_remain_sufficient_without_launch_manifest(tmp_path):
    folder, controlled, _ = manifests(tmp_path, legacy=True)
    (folder / "launch_manifest.json").unlink()
    assert telemetry.telemetry_request(folder, controlled) == ({"GPU-a", "GPU-b"}, 900)


def test_bound_launch_fields_produce_heartbeat(tmp_path, monkeypatch):
    folder, controlled, _ = manifests(tmp_path)
    monkeypatch.setattr(telemetry, "LAB", tmp_path)
    monkeypatch.setattr(sys, "argv", ["sample_resource.py", "BOUND", "--interval-seconds", "5"])
    seen = []

    def fake_sample(uuids, unit):
        seen.append((uuids, unit))
        return {"utc": "2026-09-29T00:00:00+00:00",
                "unit_state": {"ActiveState": "inactive"}}

    monkeypatch.setattr(telemetry, "sample", fake_sample)
    telemetry.main()
    assert seen == [({"GPU-a", "GPU-b"}, "grpo-lab-bound.service")]
    assert json.loads((folder / "heartbeat.json").read_text())["state"] == "inactive"
    assert len((folder / "telemetry.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("change", [
    lambda launch: launch.update(id="OTHER"),
    lambda launch: launch.update(controlled_manifest_sha256="0" * 64),
    lambda launch: launch["resource_request"].update(artifact_root="/tmp/other"),
    lambda launch: launch["resource_request"].update(physical_gpu_indices=[1, 0]),
    lambda launch: launch["resource_request"].update(timeout_seconds=1201),
    lambda launch: launch["resource_request"].update(gpu_uuids=["GPU-a", "GPU-a"]),
])
def test_identity_or_resource_mismatch_rejected(tmp_path, change):
    folder, controlled, launch = manifests(tmp_path)
    change(launch)
    (folder / "launch_manifest.json").write_text(json.dumps(launch))
    with pytest.raises(RuntimeError, match="identity differs|resources differ"):
        telemetry.telemetry_request(folder, controlled)


def test_controlled_field_mismatch_rejected_on_partial_fallback(tmp_path):
    folder, controlled, _ = manifests(tmp_path)
    controlled["resource_request"]["gpu_uuids"] = ["GPU-a", "GPU-c"]
    (folder / "manifest.json").write_text(json.dumps(controlled))
    launch = json.loads((folder / "launch_manifest.json").read_text())
    launch["controlled_manifest_sha256"] = hashlib.sha256(
        (folder / "manifest.json").read_bytes()).hexdigest()
    (folder / "launch_manifest.json").write_text(json.dumps(launch))
    with pytest.raises(RuntimeError, match="resources differ"):
        telemetry.telemetry_request(folder, controlled)
