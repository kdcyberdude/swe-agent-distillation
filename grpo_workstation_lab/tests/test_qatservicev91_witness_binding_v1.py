"""Replay the real witness over the archived V5 resident receipts on CPU."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import qatservicev91_attest as attest

ARCHIVE = ROOT / "grpo_workstation_lab/experiments/QATSERVICEV5"
OLD_PRE_SHA = "cedf102a42a59e63d73fbe9db6075ccc1173218acb825078f7cb62ebefc7f843"
QAT_PRE_SHA = "2a3e795434b216f38cca81338d919b850ef934d5fa9b1bafd6ff9b36747b2045"


def write_private(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    path.chmod(0o600)


def archived_snapshot(out: Path):
    owner = json.loads((ARCHIVE / "parent_service_owned.json").read_text())
    main, invocation = owner["main_pid"], owner["invocation_id"]
    shutil.copytree(ARCHIVE / "imports", out / "imports")
    shutil.copytree(ARCHIVE / "resident", out / "resident")
    (out / "capture").mkdir(mode=0o700)
    shutil.copyfile(ARCHIVE / "model_full_hash_preflight.json",
                    out / "model_full_hash_preflight.json")
    config = json.loads((ARCHIVE / "server_config.json").read_text())
    config["experiment_id"] = "QATSERVICEV91"
    config["argv"] = attest.launcher.argv()
    write_private(out / "server_config.json", config)
    workers = {}
    processes = {main: {"pid": main, "start_ticks": owner["main_start_ticks"],
                       "start_time_ns": 1, "cgroup": [f"0::{attest.CGROUP}"]}}
    for path in (out / "resident").glob("resident-pp*-*.json"):
        row = json.loads(path.read_text())
        pid, rank, boot = row["pid"], row["pp_rank"], row["boot_id"]
        row["max_model_len"] = 32768
        write_private(path, row)
        workers[pid] = attest.witness.UUIDS[rank]
        activation = json.loads((out / "imports" / f"activate-{pid}-{boot}.json").read_text())
        processes[pid] = {"pid": pid, "start_ticks": pid,
                          "start_time_ns": activation["time_ns"] - 1_000_000_000,
                          "cgroup": [f"0::{attest.CGROUP}"]}
    for pid in processes:
        path = out / "imports" / f"eval-scope-{pid}.json"
        row = json.loads(path.read_text())
        row["activation_capture_dir"] = str(out / "capture")
        row.update({"max_model_len": 32768, "base_and_post_request_bound": True,
                    "resident_identity_module": "vllm30_v2_resident_identity_32k_v1",
                    "resident_identity_source_sha256": attest.SOURCE_SHA[
                        "grpo_workstation_lab/adapters/vllm30_v2_resident_identity_32k_v1.py"]})
        write_private(path, row)
    state = out / "state.json"
    write_private(state, {"active_lab_jobs": [{"id": "QATSERVICEV91", "unit": attest.UNIT,
                                              "main_pid_at_launch": str(main)}]})
    properties = {"ActiveState": "active", "ControlGroup": attest.CGROUP,
                  "InvocationID": invocation, "MainPID": str(main)}
    snapshot = properties, set(processes), workers, processes, {main}
    environment = [f"GRPO_LAB_QATSERVICEV91_ACTIVATION_CAPTURE_DIR={out / 'capture'}".encode(),
                   f"PYTHONPATH={attest.launcher.SITE}:{attest.launcher.ADAPTERS}".encode()]
    return snapshot, state, lambda pid: environment if pid == main else []


class WitnessBindingTests(unittest.TestCase):
    def test_real_witness_binds_qat_receipt_after_stale_natural14_default(self):
        self.assertEqual(hashlib.sha256((ARCHIVE / "model_full_hash_preflight.json").read_bytes()).hexdigest(),
                         QAT_PRE_SHA)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            snapshot, state, environment = archived_snapshot(out)
            pins = {"installed": attest.check_small_source_pins(attest.VLLM_ROOT),
                    "manifest_sha256": "a" * 64}
            with patch.object(attest, "OUT", out), patch.object(attest, "STATE", state), \
                 patch.object(attest, "process_env", side_effect=environment), \
                 patch.object(attest.witness, "PRE_SHA", OLD_PRE_SHA):
                result = attest.attest_snapshot(snapshot, pins)
            self.assertEqual(result["checkpoint_full_hash_preflight_sha256"], QAT_PRE_SHA)
            self.assertEqual(result["unit"], attest.UNIT)
            self.assertEqual(len(result["workers"]), 3)
            self.assertNotIn("actor_control_plan_sha256", result)

    def test_changed_qat_receipt_is_rejected_by_real_witness_path(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            snapshot, state, environment = archived_snapshot(out)
            with (out / "model_full_hash_preflight.json").open("a") as stream:
                stream.write(" ")
            pins = {"installed": attest.check_small_source_pins(attest.VLLM_ROOT),
                    "manifest_sha256": "a" * 64}
            with patch.object(attest, "OUT", out), patch.object(attest, "STATE", state), \
                 patch.object(attest, "process_env", side_effect=environment), \
                 patch.object(attest.witness, "PRE_SHA", OLD_PRE_SHA):
                with self.assertRaisesRegex(RuntimeError, "full-hash preflight receipt changed"):
                    attest.attest_snapshot(snapshot, pins)


if __name__ == "__main__":
    unittest.main()
