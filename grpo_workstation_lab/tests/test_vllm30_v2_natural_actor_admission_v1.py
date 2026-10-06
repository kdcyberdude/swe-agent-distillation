"""CPU checks for the final NATURAL0 actor admission boundary."""
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import vllm30_v2_natural_actor_admission_v1 as admission  # noqa: E402


def fixture():
    pre = {"status": "live_selected_resident_identity_pass",
           "invocation_id": "a" * 32, "main_pid": 10, "main_start_ticks": 1000,
           "workers": [{"pid": 20, "start_ticks": 1001},
                       {"pid": 21, "start_ticks": 1002},
                       {"pid": 22, "start_ticks": 1003}]}
    props = {"ActiveState": "active", "InvocationID": "a" * 32,
             "ControlGroup": admission.CGROUP, "MainPID": "10"}
    processes = {pid: {"start_ticks": 1000 + pid - 10} for pid in (10, 20, 21, 22)}
    processes[20]["start_ticks"] = 1001
    processes[21]["start_ticks"] = 1002
    processes[22]["start_ticks"] = 1003
    models = {"data": [{"id": admission.ALIAS, "root": str(admission.MODEL)}]}
    return dict(pre=pre, properties=props, members={10, 20, 21, 22},
                processes=processes, actor_state="inactive",
                ss_output='LISTEN 0 128 127.0.0.1:8023 0.0.0.0:* users:(("vllm",pid=10,fd=8))',
                gpu_csv="", health_status=200, models_status=200,
                models=models, monotonic_now=1000 / os.sysconf("SC_CLK_TCK") + 100)


class ActorAdmissionTests(unittest.TestCase):
    def test_listener_must_belong_to_owned_service(self):
        line = 'LISTEN 0 128 127.0.0.1:8023 0.0.0.0:* users:(("vllm",pid=10,fd=8))'
        self.assertEqual(admission.check_listener(line, {10}), [10])
        with self.assertRaisesRegex(ValueError, "outside owned"):
            admission.check_listener(line, {20})
        with self.assertRaisesRegex(ValueError, "listener missing"):
            admission.check_listener(line.replace("8023", "8024"), {10})

    def test_common_deadline_and_identity_are_enforced(self):
        data = fixture()
        with patch.object(admission, "check_actor_plan", return_value=({"id": "VLLM30V2NATURAL0"}, "plan")), \
             patch.object(admission, "check_pressure", return_value={"selected_gpu_free_mib": {0: 3000}}):
            accepted = admission.admit(**data)
            self.assertEqual(accepted["status"], "pre_actor_admitted")
            self.assertEqual(accepted["listener_pids"], [10])
            data["monotonic_now"] += 401
            with self.assertRaisesRegex(ValueError, "common server deadline"):
                admission.admit(**data)

    def test_changed_worker_and_actor_unit_rejected(self):
        data = fixture()
        with patch.object(admission, "check_actor_plan", return_value=({"id": "VLLM30V2NATURAL0"}, "plan")), \
             patch.object(admission, "check_pressure", return_value={}):
            data["processes"][20]["start_ticks"] += 1
            with self.assertRaisesRegex(ValueError, "PP worker changed"):
                admission.admit(**data)
            data = fixture()
            data["actor_state"] = "active"
            with self.assertRaisesRegex(ValueError, "actor/service unit identity"):
                admission.admit(**data)

    def test_pressure_parser_enforces_uuid_reserve_and_zero_swap(self):
        expected = admission.UUIDS
        csv = (f"0, {expected[0]}, 3000\n1, {expected[1]}, 3100\n"
               f"5, {expected[2]}, 3200\n")
        def read(path):
            name = str(path)
            if name.endswith("memory.swap.current"):
                return "0\n"
            if name.endswith("memory.events"):
                return "oom 0\noom_kill 0\n"
            if name.endswith("memory.pressure"):
                return "some avg10=0.00\nfull avg10=0.00\n"
            if name == "/proc/meminfo":
                return "MemAvailable: 100000000 kB\n"
            raise AssertionError(name)
        with patch.object(Path, "read_text", read):
            measured = admission.check_pressure(admission.CGROUP, csv)
            self.assertEqual(measured["selected_gpu_free_mib"], {0: 3000, 1: 3100, 5: 3200})
            with self.assertRaisesRegex(ValueError, "UUID/free reserve"):
                admission.check_pressure(admission.CGROUP, csv.replace(expected[1], expected[0]))
            with self.assertRaisesRegex(ValueError, "UUID/free reserve"):
                admission.check_pressure(admission.CGROUP, csv.replace("3000", "2047"))
        def missing_events(path):
            if str(path).endswith("memory.events"):
                return "low 0\n"
            return read(path)
        with patch.object(Path, "read_text", missing_events), self.assertRaisesRegex(
                ValueError, "metrics missing"):
            admission.check_pressure(admission.CGROUP, csv)
        def missing_full(path):
            if str(path).endswith("memory.pressure"):
                return "some avg10=0.00\n"
            return read(path)
        with patch.object(Path, "read_text", missing_full), self.assertRaisesRegex(
                ValueError, "metrics missing"):
            admission.check_pressure(admission.CGROUP, csv)

    def test_live_admit_consumes_five_part_witness_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pre = {"status": "live_selected_resident_identity_pass",
                   "listener_owner_pids": [10]}
            (root / "pre_request_attestation.json").write_text(json.dumps(pre))
            snapshot = ({"ActiveState": "active"}, {10}, {},
                        {10: {"start_ticks": 1000}}, {10})
            outputs = iter((SimpleNamespace(stdout="ActiveState=inactive\n"),
                            SimpleNamespace(stdout="listener"), SimpleNamespace(stdout="gpu")))
            with patch.object(admission, "ARTIFACT", root), \
                 patch.object(admission, "attest_live_pre", return_value=pre), \
                 patch.object(admission, "live_snapshot", return_value=snapshot), \
                 patch.object(admission, "private"), \
                 patch.object(admission, "_get", side_effect=[(200, b""), (200, b"{}")]), \
                 patch.object(admission.subprocess, "run", side_effect=lambda *a, **k: next(outputs)), \
                 patch.object(admission, "admit", return_value={"status": "pre_actor_admitted"}):
                result = admission.live_admit()
            self.assertEqual(result["status"], "pre_actor_admitted")
            self.assertEqual(result["pre_request_receipt_sha256"], admission._sha(
                (root / "pre_request_attestation.json").read_bytes()))

    def test_saved_pre_attestation_ignores_only_reconstructed_wall_nanoseconds(self):
        saved = {"invocation_id": "same", "unit_processes": [
            {"pid": 10, "start_ticks": 1234, "start_time_ns": 1000000000}]}
        fresh = {"invocation_id": "same", "unit_processes": [
            {"pid": 10, "start_ticks": 1234, "start_time_ns": 1000000009}]}
        self.assertEqual(admission.stable_pre_attestation(saved),
                         admission.stable_pre_attestation(fresh))
        fresh["unit_processes"][0]["start_ticks"] = 1235
        self.assertNotEqual(admission.stable_pre_attestation(saved),
                            admission.stable_pre_attestation(fresh))

    def test_actor_source_pin_checked_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            root.chmod(0o700)
            original = admission.ARTIFACT / "actor_control_plan.json"
            plan = json.loads(original.read_text())
            plan["actor_source_sha256"] = "0" * 64
            raw = (json.dumps(plan, sort_keys=True) + "\n").encode()
            saved = root / "actor_control_plan.json"
            saved.write_bytes(raw)
            saved.chmod(0o600)
            with patch.object(admission, "ARTIFACT", root), \
                 patch.object(admission, "ACTOR_PLAN_SHA", admission._sha(raw)):
                with self.assertRaisesRegex(ValueError, "actor source changed"):
                    admission.check_actor_plan()


if __name__ == "__main__":
    unittest.main()
