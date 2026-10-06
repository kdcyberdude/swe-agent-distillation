"""CPU-only exact-capture and no-update rejection tests."""

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import subprocess
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import natural17_bf16_false_v1 as candidate  # noqa: E402
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import natural17_bf16_false_monitor_v1 as monitor  # noqa: E402
import natural17_bf16_false_exec_v1 as executor  # noqa: E402
import lease_run  # noqa: E402


class Natural17Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(candidate.MANIFEST.read_text())

    def setUp(self):
        journal = patch.object(monitor, "unit_start_events",
                               return_value=[{"__CURSOR": "cursor-A"}])
        journal.start()
        self.addCleanup(journal.stop)
        live = patch.object(monitor, "original_process_or_cgroup_alive", return_value=False)
        live.start()
        self.addCleanup(live.stop)

    def fixture(self, directory):
        root = Path(directory)
        for name in self.manifest["natural17_sha256"]:
            shutil.copyfile(candidate.CAPTURE / name, root / name)
        return root

    def repin(self, root, manifest, *names):
        for name in names:
            manifest["natural17_sha256"][name] = candidate.replay.file_sha(root / name)

    def test_exact_capture_and_no_update_contract(self):
        case = candidate.validate_capture(candidate.CAPTURE, self.manifest)
        self.assertEqual((len(case["prompt"]), len(case["generated"])), (1302, 183))
        self.assertEqual(case["generated"][-1], 50)
        self.assertEqual(case["action_mask"].count(1), 183)
        self.assertFalse(self.manifest["optimizer_step"])
        self.assertFalse(self.manifest["qualified_for_optimizer"])
        candidate.validate_sources(self.manifest)

    def test_changed_token_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.fixture(directory)
            path = root / "action.response.body"
            row = json.loads(path.read_text())
            row["choices"][0]["token_ids"][20] += 1
            path.write_text(json.dumps(row))
            http = root / "action.http.json"
            meta = json.loads(http.read_text())
            meta["response_sha256"] = candidate.replay.file_sha(path)
            http.write_text(json.dumps(meta))
            manifest = copy.deepcopy(self.manifest)
            self.repin(root, manifest, "action.response.body", "action.http.json")
            with self.assertRaisesRegex(ValueError, "Exact token"):
                candidate.validate_capture(root, manifest)

    def test_missing_terminal_token_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.fixture(directory)
            path = root / "natural_join.json"
            row = json.loads(path.read_text())
            row["result"]["generated_token_ids"].pop()
            path.write_text(json.dumps(row))
            post = root / "post_request_attestation.json"
            receipt = json.loads(post.read_text())
            receipt["natural_join_sha256"] = candidate.replay.file_sha(path)
            post.write_text(json.dumps(receipt))
            manifest = copy.deepcopy(self.manifest)
            self.repin(root, manifest, "natural_join.json", "post_request_attestation.json")
            with self.assertRaisesRegex(ValueError, "Exact token"):
                candidate.validate_capture(root, manifest)

    def test_nonfinite_raw_score_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.fixture(directory)
            path = root / "natural_join.json"
            row = json.loads(path.read_text())
            row["result"]["raw_model_logprobs"][0] = float("nan")
            path.write_text(json.dumps(row))
            post = root / "post_request_attestation.json"
            receipt = json.loads(post.read_text())
            receipt["natural_join_sha256"] = candidate.replay.file_sha(path)
            post.write_text(json.dumps(receipt))
            manifest = copy.deepcopy(self.manifest)
            self.repin(root, manifest, "natural_join.json", "post_request_attestation.json")
            with self.assertRaisesRegex(ValueError, "finite neutral density"):
                candidate.validate_capture(root, manifest)

    def test_wrong_service_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.fixture(directory)
            path = root / "pre_request_attestation.json"
            row = json.loads(path.read_text())
            row["unit"] = "grpo-lab-foreign.service"
            path.write_text(json.dumps(row))
            post = root / "post_request_attestation.json"
            receipt = json.loads(post.read_text())
            receipt["pre_request_attestation_sha256"] = candidate.replay.file_sha(path)
            post.write_text(json.dumps(receipt))
            manifest = copy.deepcopy(self.manifest)
            self.repin(root, manifest, "pre_request_attestation.json", "post_request_attestation.json")
            with self.assertRaisesRegex(ValueError, "Wrong service identity"):
                candidate.validate_capture(root, manifest)

    def test_source_hash_mismatch_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["code_sha256"]["grpo_workstation_lab/adapters/replay_v3_first.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Source hash mismatch"):
            candidate.validate_sources(manifest)

    def test_no_update_semantics_cannot_be_overridden(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["optimizer_step"] = True
        with self.assertRaisesRegex(ValueError, "No-update"):
            candidate.validate_sources(manifest)
        manifest["optimizer_step"] = False
        manifest["qualified_for_optimizer"] = True
        with self.assertRaisesRegex(ValueError, "No-update"):
            candidate.validate_sources(manifest)

    def test_frozen_numerical_gate_cannot_be_relaxed(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["numerical_gate"]["max_absolute_nat_max"] = 0.21
        with self.assertRaisesRegex(ValueError, "Frozen 0.02/0.10"):
            candidate.validate_capture(candidate.CAPTURE, manifest)

    def receipt_fixture(self, root, *, outer_code=0):
        manifest = self.manifest
        plan = json.loads(monitor.PLAN.read_text())
        source_sha256 = lease_run.snapshot_code(candidate.MANIFEST,
            candidate.MANIFEST.read_bytes(), manifest["command"], root)
        launch = {"returncode": 0, "stdout": "",
            "stderr": f"Running as unit: {monitor.UNIT}; invocation ID: {'a' * 32}\n",
            "argv": monitor.systemd_command(manifest), "source_sha256": source_sha256}
        (root / "launch.json").write_text(json.dumps(launch))
        lease = {"id": manifest["id"], "unit": monitor.UNIT,
            "gpu_uuids": manifest["resource_request"]["gpu_uuids"],
            "artifact_root": str(root), "timeout_seconds": 900,
            "main_pid_at_launch": "1234"}
        outer = {"returncode": outer_code, "argv": plan["gpu_lease_command"],
                 "stdout": json.dumps(lease) + "\n" if outer_code == 0 else "",
                 "stderr": ""}
        (root / "lease_invocation.json").write_text(json.dumps(outer))
        self.main_receipts(root)
        return plan

    def test_actual_launcher_snapshot_binds_wrapper_not_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = lease_run.snapshot_code(candidate.MANIFEST,
                candidate.MANIFEST.read_bytes(), self.manifest["command"], root)
            wrapper = "grpo_workstation_lab/orchestration/natural17_bf16_false_exec_v1.py"
            adapter = "grpo_workstation_lab/adapters/natural17_bf16_false_v1.py"
            self.assertEqual(snapshot[wrapper], self.manifest["code_sha256"][wrapper])
            self.assertNotIn(adapter, snapshot)
            self.assertEqual(snapshot[
                "grpo_workstation_lab/experiments/NATURAL17BF16FALSEV1/manifest.json"],
                candidate.replay.file_sha(candidate.MANIFEST))

    def main_receipts(self, root, *, returncode=0):
        start = {"invocation_id": "a" * 32, "main_pid": 1234,
                 "main_pid_start_ticks": 98765,
                 "cgroup_text": "0::/user.slice/" + monitor.UNIT + "\n",
                 "start_monotonic_ns": 1000000000}
        (root / "main_start.json").write_text(json.dumps(start))
        (root / "main_exit.json").write_text(json.dumps({**start,
            "returncode": returncode, "exit_monotonic_ns": 2000000000}))
        return start

    def row(self, invocation="a" * 32, *, active=True):
        return {"ActiveState": "active" if active else "inactive",
                "InvocationID": invocation, "MainPID": "1234" if active else "0",
                "ControlGroup": "/user.slice/" + monitor.UNIT if active else "",
                "Result": "success", "ExecMainStatus": "0",
                "MemorySwapCurrent": "0"}

    def test_returned_A_current_B_rejected_before_binding_or_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = self.receipt_fixture(root)
            with patch.object(monitor, "OUT", root), patch.object(
                    monitor, "properties", return_value=self.row("b" * 32)), patch.object(
                    monitor.subprocess, "run") as called:
                with self.assertRaisesRegex(RuntimeError, "Returned invocation differs"):
                    monitor.returned_owner(self.manifest, plan)
                self.assertFalse((root / "monitor_ownership.json").exists())
                called.assert_not_called()

    def test_timeout_after_A_current_B_remains_unresolved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = self.receipt_fixture(root, outer_code=124)
            with patch.object(monitor, "OUT", root), patch.object(
                    monitor, "properties", return_value=self.row("b" * 32)), patch.object(
                    monitor.subprocess, "run") as called:
                with self.assertRaisesRegex(RuntimeError, "identity unresolved"):
                    monitor.returned_owner(self.manifest, plan)
                self.assertFalse((root / "monitor_ownership.json").exists())
                called.assert_not_called()

    def test_stop_recheck_rejects_replacement_after_first_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = self.receipt_fixture(root)
            with patch.object(monitor, "OUT", root):
                owner = monitor.returned_owner(self.manifest, plan, current=self.row())
                monitor.save_owner(owner)
                with patch.object(monitor, "properties", side_effect=[self.row(), self.row()]), patch.object(
                        monitor.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as stopped:
                    monitor.stop_exact(owner, "pressure")
                    stopped.assert_called_once()
                with patch.object(monitor, "properties", return_value=self.row("b" * 32)), patch.object(
                        monitor.subprocess, "run") as stopped:
                    with self.assertRaisesRegex(RuntimeError, "refusing foreign stop"):
                        monitor.stop_exact(owner, "pressure_again")
                    stopped.assert_not_called()

    def test_terminal_turnover_rejects_saved_summary(self):
        owner = {"invocation_id": "a" * 32, "control_group": "/user.slice/" + monitor.UNIT,
                 "main_pid": 1234}
        with patch.object(monitor, "check_plan", return_value=({}, self.manifest)), patch.object(
                monitor, "returned_owner", return_value=owner), patch.object(
                monitor, "save_owner"), patch.object(
                monitor, "properties", return_value=self.row("b" * 32, active=False)):
            with self.assertRaisesRegex(RuntimeError, "terminal proof"):
                monitor.run()

    def terminal_fixture(self, root):
        start = self.main_receipts(root)
        owner = {"invocation_id": "a" * 32,
                 "control_group": "/user.slice/" + monitor.UNIT,
                 "main_pid": 1234,
                 "main_pid_start_ticks": start["main_pid_start_ticks"],
                 "main_start_sha256": candidate.replay.file_sha(root / "main_start.json"),
                 "unit_start_cursor": "cursor-A",
                 "manifest_sha256": candidate.replay.file_sha(candidate.MANIFEST)}
        workers = {uuid: 200 + i for i, uuid in enumerate(
            self.manifest["resource_request"]["gpu_uuids"])}
        (root / "monitor_worker_binding.json").write_text(json.dumps({
            "invocation_id": owner["invocation_id"],
            "control_group": owner["control_group"], "workers": workers}))
        frozen = candidate.validate_capture(candidate.CAPTURE, self.manifest)
        server = frozen["server_scores"]
        action_sha256 = candidate.replay.digest(json.dumps(
            frozen["generated"], separators=(",", ":")).encode())
        prefixes = {label: candidate.replay.compare_prefix(server, server[:index + 1], index)
                    for label, index in candidate.replay.PREFIX_ACTION_INDICES.items()}
        rank_results = []
        for rank in range(6):
            path = root / f"rank_{rank}.json"
            path.write_text(json.dumps({"rank": rank,
                "rank_identity": {"gpu_uuid": self.manifest["resource_request"]["gpu_uuids"][rank]},
                "replay_manifest_sha256": owner["manifest_sha256"],
                "input_manifest_sha256": owner["manifest_sha256"],
                "action_capture_sha256": self.manifest["natural17_sha256"]["natural_join.json"],
                "v3_contract_sha256": self.manifest["contract_sha256"],
                "local_base_sha256": self.manifest["base_sha256"],
                "action_token_ids_sha256": action_sha256,
                "prompt_length": 1302, "generated_action_count": 183,
                "mask": frozen["context"],
                "policy": "exact packed QAT base + zero rank32 q/v LoRA",
                "attention_backend": "math_sdpa", "root_fsdp_forward": True,
                "full_per_action_prefix_invariance_verified": False,
                "gradient_sensitivity_measured": False,
                "optimizer_step": False, "qualified_for_optimizer": False,
                "comparison": candidate.replay.compare_scores(server, server),
                "sampled_suffix_invariance": prefixes}))
            rank_results.append({"rank": rank, "rank_report_sha256":
                candidate.replay.file_sha(path), "parity_pass": True,
                "suffix_sample_pass": True})
        summary = {"status": "passed_bounded_replay",
            "replay_manifest_sha256": owner["manifest_sha256"],
            "input_manifest_sha256": owner["manifest_sha256"],
            "action_capture_sha256": self.manifest["natural17_sha256"]["natural_join.json"],
            "v3_contract_sha256": self.manifest["contract_sha256"],
            "optimizer_step": False, "qualified_for_optimizer": False,
            "full_per_action_prefix_invariance_verified": False,
            "all_six_per_rank_action_parity_pass": True,
            "all_six_sampled_suffix_checks_pass": True,
            "rank_results": rank_results}
        (root / "replay.json").write_text(json.dumps(summary))
        self.precision_fixture(root, owner)
        return owner, summary

    def precision_fixture(self, root, owner):
        frozen = candidate.validate_capture(candidate.CAPTURE, self.manifest)
        ids = frozen["prompt"] + frozen["generated"]
        workers = json.loads((root / "monitor_worker_binding.json").read_text())["workers"]
        for rank in range(6):
            report = json.loads((root / f"rank_{rank}.json").read_text())
            full = report["comparison"]["learner_raw_logprobs"]
            for label in candidate.LABELS:
                count = 183 if label == "full" else candidate.replay.PREFIX_ACTION_INDICES[label] + 1
                scores = full[:count]
                row = {"experiment_id": "NATURAL17BF16FALSEV1", "rank": rank, "label": label,
                    "gpu_uuid": candidate.replay.UUIDS[rank],
                    "pid": workers[candidate.replay.UUIDS[rank]], "start_ticks": 300 + rank,
                    "invocation_id": owner["invocation_id"], "manifest_sha256": owner["manifest_sha256"],
                    "bf16_reduction_before": False, "bf16_reduction_after": False,
                    "optimizer_step": False, "score_count": count, "scores": scores,
                    "action_positions": list(range(1302, 1302 + count)),
                    "input_ids_sha256": candidate.replay.digest(json.dumps(
                        ids[:1302 + count], separators=(",", ":")).encode()),
                    "score_array_sha256": candidate.replay.digest(json.dumps(
                        scores, separators=(",", ":")).encode())}
                (root / f"precision_rank_{rank}_{label}.json").write_text(json.dumps(row))

    def test_failed_A_with_prewritten_passing_files_is_not_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, _ = self.terminal_fixture(root)
            failed = self.row(active=False)
            failed.update({"ActiveState": "failed", "Result": "exit-code",
                           "ExecMainStatus": "1"})
            with patch.object(monitor, "OUT", root):
                with self.assertRaisesRegex(RuntimeError, "Prewritten passing"):
                    monitor.terminal_result(failed, owner, self.manifest)
                self.assertEqual(monitor.terminal_result(self.row(active=False),
                    owner, self.manifest)["classification"], "passed_bounded_replay")

    def test_successful_A_to_blank_terminal_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, _ = self.terminal_fixture(root)
            with patch.object(monitor, "OUT", root):
                result = monitor.terminal_result(self.row("", active=False), owner,
                                                 self.manifest)
            self.assertEqual(result["classification"], "passed_bounded_replay")

    def test_A_to_B_to_blank_terminal_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, _ = self.terminal_fixture(root)
            with patch.object(monitor, "OUT", root), patch.object(
                    monitor, "unit_start_events", return_value=[
                        {"__CURSOR": "cursor-A"}, {"__CURSOR": "cursor-B"}]):
                with self.assertRaisesRegex(RuntimeError, "turnover"):
                    monitor.terminal_result(self.row("", active=False), owner,
                                            self.manifest)

    def test_blank_terminal_with_live_original_cgroup_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, _ = self.terminal_fixture(root)
            with patch.object(monitor, "OUT", root), patch.object(
                    monitor, "original_process_or_cgroup_alive", return_value=True):
                with self.assertRaisesRegex(RuntimeError, "terminal proof"):
                    monitor.terminal_result(self.row("", active=False), owner,
                                            self.manifest)

    def test_blank_terminal_without_A_exit_receipt_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, _ = self.terminal_fixture(root)
            (root / "main_exit.json").unlink()
            with patch.object(monitor, "OUT", root), self.assertRaisesRegex(
                    RuntimeError, "receipt missing"):
                monitor.terminal_result(self.row("", active=False), owner, self.manifest)

    def test_blank_terminal_with_B_exit_receipt_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, _ = self.terminal_fixture(root)
            ended = json.loads((root / "main_exit.json").read_text())
            ended["invocation_id"] = "b" * 32
            (root / "main_exit.json").write_text(json.dumps(ended))
            with patch.object(monitor, "OUT", root), self.assertRaisesRegex(
                    RuntimeError, "Original A main process"):
                monitor.terminal_result(self.row("", active=False), owner, self.manifest)

    def test_failed_A_exit_receipt_cannot_claim_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, _ = self.terminal_fixture(root)
            ended = json.loads((root / "main_exit.json").read_text())
            ended["returncode"] = 1
            (root / "main_exit.json").write_text(json.dumps(ended))
            with patch.object(monitor, "OUT", root), self.assertRaisesRegex(
                    RuntimeError, "did not exit successfully"):
                monitor.terminal_result(self.row("", active=False), owner, self.manifest)

    def test_executor_create_only_receipts_and_bounded_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = {"invocation_id": "a" * 32, "main_pid": 1234,
                        "main_pid_start_ticks": 9,
                        "cgroup_text": "0::/user.slice/" + monitor.UNIT,
                        "start_monotonic_ns": 100}
            with patch.object(executor, "OUT", root), patch.object(
                    executor, "self_identity", return_value=identity), patch.object(
                    executor.time, "monotonic_ns", return_value=200):
                self.assertEqual(executor.run_child(["/bin/true"]), 0)
                self.assertEqual(json.loads((root / "main_exit.json").read_text())[
                    "returncode"], 0)
                with self.assertRaises(FileExistsError):
                    executor.run_child(["/bin/true"])

    def test_forged_passing_summary_rejects_failing_rank_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, summary = self.terminal_fixture(root)
            report_path = root / "rank_0.json"
            report = json.loads(report_path.read_text())
            report["comparison"]["learner_raw_logprobs"] = [0.0] * 183
            report_path.write_text(json.dumps(report))
            summary["rank_results"][0]["rank_report_sha256"] = candidate.replay.file_sha(report_path)
            (root / "replay.json").write_text(json.dumps(summary))
            with patch.object(monitor, "OUT", root), self.assertRaisesRegex(
                    RuntimeError, "action scores or frozen"):
                monitor.terminal_result(self.row(active=False), owner, self.manifest)

    def test_self_consistent_failing_rank_cannot_claim_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, summary = self.terminal_fixture(root)
            report_path = root / "rank_0.json"
            report = json.loads(report_path.read_text())
            server = candidate.validate_capture(candidate.CAPTURE, self.manifest)["server_scores"]
            report["comparison"] = candidate.replay.compare_scores(server,
                [value + 1.0 for value in server])
            report_path.write_text(json.dumps(report))
            summary["rank_results"][0]["rank_report_sha256"] = candidate.replay.file_sha(report_path)
            (root / "replay.json").write_text(json.dumps(summary))
            with patch.object(monitor, "OUT", root), self.assertRaisesRegex(
                    RuntimeError, "Rank-to-summary"):
                monitor.terminal_result(self.row(active=False), owner, self.manifest)

    def test_consistent_failed_rank_remains_numerical_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, summary = self.terminal_fixture(root)
            report_path = root / "rank_0.json"
            report = json.loads(report_path.read_text())
            server = candidate.validate_capture(candidate.CAPTURE, self.manifest)["server_scores"]
            report["comparison"] = candidate.replay.compare_scores(server,
                [value + 1.0 for value in server])
            report_path.write_text(json.dumps(report))
            summary["rank_results"][0]["rank_report_sha256"] = candidate.replay.file_sha(report_path)
            summary["rank_results"][0]["parity_pass"] = False
            summary["all_six_per_rank_action_parity_pass"] = False
            summary["status"] = "failed_numerical_gate"
            (root / "replay.json").write_text(json.dumps(summary))
            self.precision_fixture(root, owner)
            ended = json.loads((root / "main_exit.json").read_text())
            ended["returncode"] = 1
            (root / "main_exit.json").write_text(json.dumps(ended))
            failed = self.row(active=False)
            failed.update({"ActiveState": "failed", "Result": "exit-code",
                           "ExecMainStatus": "1"})
            with patch.object(monitor, "OUT", root):
                result = monitor.terminal_result(failed, owner, self.manifest)
                self.assertEqual(result["classification"], "failed_numerical_gate")
                self.assertFalse(result["qualified_for_optimizer"])

    def test_precision_flag_worker_input_or_vector_tamper_is_rejected(self):
        for field, value in (("bf16_reduction_after", True), ("pid", 9999),
                             ("input_ids_sha256", "0" * 64), ("scores", [0.0] * 183)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                owner, _ = self.terminal_fixture(root)
                path = root / "precision_rank_0_full.json"
                row = json.loads(path.read_text())
                row[field] = value
                path.write_text(json.dumps(row))
                with patch.object(monitor, "OUT", root), self.assertRaisesRegex(
                        RuntimeError, "precision worker/flag/score"):
                    monitor.terminal_result(self.row(active=False), owner, self.manifest)

    def test_missing_precision_vector_cannot_claim_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, _ = self.terminal_fixture(root)
            (root / "precision_rank_3_midpoint.json").unlink()
            with patch.object(monitor, "OUT", root), self.assertRaisesRegex(
                    RuntimeError, "precision score receipt missing"):
                monitor.terminal_result(self.row(active=False), owner, self.manifest)

    def test_missing_suffix_cannot_claim_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner, summary = self.terminal_fixture(root)
            report_path = root / "rank_0.json"
            report = json.loads(report_path.read_text())
            del report["sampled_suffix_invariance"]["midpoint"]
            report_path.write_text(json.dumps(report))
            summary["rank_results"][0]["rank_report_sha256"] = candidate.replay.file_sha(report_path)
            (root / "replay.json").write_text(json.dumps(summary))
            with patch.object(monitor, "OUT", root), self.assertRaisesRegex(
                    RuntimeError, "Fixed sampled suffix"):
                monitor.terminal_result(self.row(active=False), owner, self.manifest)

    def test_missing_and_truncated_log_are_bounded_states(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(monitor.log_state(root / "unit.log", -1)[0], "missing")
            (root / "unit.log").write_text("123")
            self.assertEqual(monitor.log_state(root / "unit.log", 5)[0], "truncated")
            (root / "unit.log").unlink()
            owner = {"invocation_id": "a" * 32,
                     "control_group": "/user.slice/" + monitor.UNIT,
                     "main_pid": 1234}
            ticks = iter(range(0, 200, 10))
            uuids = self.manifest["resource_request"]["gpu_uuids"]
            with patch.object(monitor, "OUT", root), patch.object(
                    monitor, "check_plan", return_value=({}, self.manifest)), patch.object(
                    monitor, "returned_owner", return_value=owner), patch.object(
                    monitor, "save_owner"), patch.object(
                    monitor, "properties", return_value=self.row()), patch.object(
                    monitor, "sample", return_value={"host_memory": {"MemAvailable_kib": 200*1024*1024},
                                                     "disk_free_bytes": 200*1024**3}), patch.object(
                    monitor, "selected_workers", return_value=dict(zip(uuids, range(200, 206)))), patch.object(
                    monitor, "gpu_free_gate"), patch.object(
                    monitor.time, "monotonic", side_effect=lambda: next(ticks)), patch.object(
                    monitor.time, "sleep"), patch.object(monitor, "stop_exact") as stopped:
                monitor.run()
                stopped.assert_called_once_with(owner, "unit_log_missing_30s")


class PrecisionScorerTests(unittest.TestCase):
    class Tensor(list):
        def tolist(self):
            return list(self)

    def test_run_restores_precision_and_bindings_after_child_failure(self):
        matmul = SimpleNamespace(allow_bf16_reduced_precision_reduction=True)
        torch = SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul)))
        original_bindings = (candidate.base.OUT, candidate.base.MANIFEST, candidate.base.validate_sources)
        original_score = candidate.replay.score
        def failed(unused):
            self.assertIs(matmul.allow_bf16_reduced_precision_reduction, False)
            raise ValueError("deliberate numerical failure")
        env = {"QAT_LAB_GPU_LEASE": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
               "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5", "LOCAL_RANK": "0"}
        with patch.dict(sys.modules, {"torch": torch}), patch.dict(candidate.os.environ, env), \
                patch.object(candidate.base, "run", side_effect=failed):
            with self.assertRaisesRegex(ValueError, "deliberate numerical failure"):
                candidate.run(candidate.OUT)
        self.assertIs(matmul.allow_bf16_reduced_precision_reduction, True)
        self.assertEqual(original_bindings,
            (candidate.base.OUT, candidate.base.MANIFEST, candidate.base.validate_sources))
        self.assertIs(candidate.replay.score, original_score)

    def test_real_scorer_wrapper_persists_all_four_cpu_vectors(self):
        manifest = json.loads(candidate.MANIFEST.read_text())
        case = candidate.validate_capture(candidate.CAPTURE, manifest)
        torch = SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(
            matmul=SimpleNamespace(allow_bf16_reduced_precision_reduction=False))))
        original = lambda policy, ids, positions, resum: [float(i) for i in range(len(positions))]
        with tempfile.TemporaryDirectory() as directory, patch.object(candidate, "OUT", Path(directory)), \
                patch.dict(candidate.os.environ, {"INVOCATION_ID": "a" * 32}):
            score = candidate.make_scorer(original, torch, 0, case, "b" * 64)
            ids = case["prompt"] + case["generated"]
            for label in candidate.LABELS:
                count = 183 if label == "full" else candidate.replay.PREFIX_ACTION_INDICES[label] + 1
                result = score(None, self.Tensor(ids[:1302 + count]),
                               self.Tensor(case["action_positions"][:count]), None)
                self.assertEqual(len(result), count)
                saved = json.loads((Path(directory) / f"precision_rank_0_{label}.json").read_text())
                self.assertEqual(saved["scores"], result)
                self.assertFalse(saved["bf16_reduction_after"])
            with self.assertRaisesRegex(ValueError, "extra scoring"):
                score(None, self.Tensor(ids), self.Tensor(case["action_positions"]), None)

    def test_permission_changes_during_score_cannot_write_success(self):
        manifest = json.loads(candidate.MANIFEST.read_text())
        case = candidate.validate_capture(candidate.CAPTURE, manifest)
        matmul = SimpleNamespace(allow_bf16_reduced_precision_reduction=False)
        torch = SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul)))
        def original(policy, ids, positions, resum):
            matmul.allow_bf16_reduced_precision_reduction = True
            return [0.0] * len(positions)
        with tempfile.TemporaryDirectory() as directory, patch.object(candidate, "OUT", Path(directory)):
            score = candidate.make_scorer(original, torch, 0, case, "b" * 64)
            with self.assertRaisesRegex(ValueError, "permission changed"):
                score(None, self.Tensor(case["prompt"] + case["generated"]),
                      self.Tensor(case["action_positions"]), None)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
