import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB.parent / "grpo_workstation_lab/orchestration"))
import run_one_openscience_v18 as runner  # noqa: E402
import openscience_live_qat_v18 as live  # noqa: E402
import lease_run  # noqa: E402


def inspected(root: Path, name="owned", marker="marker", cid="a" * 64):
    mounts = runner.expected_mounts(root)
    configured = [{"Type": "bind", "Source": str(source), "Target": target,
                   "ReadOnly": readonly} for target, (source, readonly) in mounts.items()]
    actual = [{"Type": "bind", "Source": str(source), "Destination": target,
               "RW": not readonly} for target, (source, readonly) in mounts.items()]
    return {"Image": runner.IMAGE_ID, "Name": "/" + name, "Id": cid,
            "Config": {"Image": runner.IMAGE,
                       "User": f"{runner.os.getuid()}:{runner.os.getgid()}",
                       "Labels": {runner.MARKER_LABEL: marker},
                       "Env": [f"{k}={v}" for k, v in runner.base.isolated_env().items()]},
            "HostConfig": {"NetworkMode": "none", "Privileged": False,
                           "CapAdd": None, "CapDrop": ["ALL"],
                           "SecurityOpt": ["no-new-privileges"],
                           "NanoCpus": 2_000_000_000, "Memory": 8 * 1024**3,
                           "MemorySwap": 8 * 1024**3, "PidsLimit": 128,
                           "PidMode": "", "IpcMode": "private", "Binds": None,
                           "Devices": [], "DeviceRequests": None, "Mounts": configured},
            "Mounts": actual}


class InspectTests(unittest.TestCase):
    def test_private_config_uses_outer_sandbox_and_only_local_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "episode"
            server = Path(directory) / "server.json"
            server.write_text("{}")
            runner.prepare(root, {"model": runner.MODEL, "context": 32768,
                                  "max_output": 2048, "steps": 3,
                                  "task_manifest_path": str(LAB / "experiments/OPENSCIENCEREALTASKV9_LEASE/manifest.json"),
                                  "server_config_path": str(server),
                                  "server_config_sha256": runner.base.sha256(server)})
            config = json.loads((root / "private/config/openscience.json").read_text())
            self.assertEqual(config["sandbox"], {"enabled": False})
            self.assertEqual(runner.base.sha256(root / "private/data/bin/rg"), runner.offline.HELPER_SHA)
            self.assertEqual(config["model"], "local/" + runner.MODEL)
            self.assertEqual(config["permission"]["webfetch"], "deny")
            self.assertEqual(config["provider"]["local"]["models"][runner.MODEL]
                             ["limit"], {"context": 32768, "output": 2048})

    def test_exact_seven_mounts_and_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = inspected(root)
            proof = runner.validate_inspect(value, root, "owned", "marker")
            self.assertEqual(len(proof["mounts"]), 7)
            self.assertEqual(proof["network"], "none")
            argv = runner.container_command(root, "owned", "marker")
            self.assertIn("--network=none", argv)
            self.assertIn("--memory-swap=8g", argv)
            self.assertEqual(argv.count("--mount"), 7)
            self.assertNotIn("/var/run/docker.sock", " ".join(argv))

    def test_rejects_hidden_mount_credential_or_wrong_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mutation in (
                lambda x: x["Mounts"].append({"Destination": "/secrets"}),
                lambda x: x["Config"]["Env"].append("OPENAI_API_KEY=secret"),
                lambda x: x["Config"]["Labels"].update({runner.MARKER_LABEL: "other"}),
                lambda x: x["HostConfig"].update({"MemorySwap": -1}),
                lambda x: x["Config"].update({"User": "0:0"}),
            ):
                value = inspected(root)
                mutation(value)
                with self.assertRaises(RuntimeError):
                    runner.validate_inspect(value, root, "owned", "marker")

    def test_actor_user_is_host_owner_and_lowercase_docker_absence_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv = runner.container_command(root, "owned", "marker")
            self.assertEqual(argv[argv.index("--user") + 1],
                             f"{runner.os.getuid()}:{runner.os.getgid()}")
            for stderr in ("Error: No such object: owned", "error: no such object: owned"):
                with self.subTest(stderr=stderr), patch.object(runner.subprocess, "run",
                        return_value=SimpleNamespace(returncode=1, stderr=stderr)):
                    self.assertIsNone(runner.inspect_owned("owned", "marker", root))
            with patch.object(runner.subprocess, "run", return_value=SimpleNamespace(
                    returncode=1, stderr="permission denied")), self.assertRaisesRegex(
                    RuntimeError, "inspection failed"):
                runner.inspect_owned("owned", "marker", root)

    def test_ambiguous_launch_is_unresolved_and_never_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            record = {"status": "running", "cleanup": {}}
            with patch.object(runner, "inspect_owned", return_value=None), patch.object(
                    runner.proven, "checked") as checked:
                runner.reconcile_attempt(Path(directory), record, "owned", "marker",
                                         launch_confirmed=False)
            checked.assert_not_called()
            self.assertIn("unresolved_container", record)
            self.assertEqual(record["status"], "error")

    def test_remove_exact_owned_id_only(self):
        with tempfile.TemporaryDirectory() as directory:
            cid = "b" * 64
            record = {"status": "running", "cleanup": {}, "actor_container_id": cid}
            with patch.object(runner, "inspect_owned", side_effect=[(cid, {"id": cid}), None]), patch.object(
                    runner.proven, "checked") as checked:
                runner.reconcile_attempt(Path(directory), record, "owned", "marker",
                                         launch_confirmed=True)
            checked.assert_called_once_with(["docker", "rm", "-f", cid], timeout=20)
            self.assertTrue(record["cleanup"]["actor_removed"])

    def test_same_marker_replacement_id_is_not_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            original, replacement = "a" * 64, "b" * 64
            record = {"status": "running", "cleanup": {}, "actor_container_id": original,
                      "actor_returned_id": original}
            with patch.object(runner, "inspect_owned", return_value=(replacement,
                    {"id": replacement})), patch.object(runner.proven, "checked") as checked:
                runner.reconcile_attempt(Path(directory), record, "owned", "marker",
                                         launch_confirmed=True)
            checked.assert_not_called()
            self.assertEqual(record["status"], "error")
            self.assertIn("Docker actor ID changed", record["unresolved_container"]["reason"])

    def test_unconfirmed_returned_id_turnover_is_not_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            original, replacement = "a" * 64, "b" * 64
            record = {"status": "running", "cleanup": {}, "actor_returned_id": original}
            with patch.object(runner, "inspect_owned", return_value=(replacement,
                    {"id": replacement})), patch.object(runner.proven, "checked") as checked:
                runner.reconcile_attempt(Path(directory), record, "owned", "marker",
                                         launch_confirmed=False)
            checked.assert_not_called()
            self.assertEqual(record["status"], "error")

    def test_docker_identity_turnover_is_unresolved_without_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            record = {"status": "running", "cleanup": {}}
            with patch.object(runner, "inspect_owned", side_effect=RuntimeError(
                    "Docker invocation marker drift")), patch.object(
                    runner.proven, "checked") as checked:
                runner.reconcile_attempt(Path(directory), record, "owned", "marker",
                                         launch_confirmed=True)
            checked.assert_not_called()
            self.assertEqual(record["status"], "error")
            self.assertIn("unresolved_container", record)


class VerifierTests(unittest.TestCase):
    def test_existing_verifier_gets_exact_owned_label(self):
        class Harness:
            def command(self, args, **_kwargs):
                return args

            def verify(self, task, patch, root):
                args = self.command(["docker", "run", "-d", "--name",
                    f"verify-{__import__('os').getpid()}-{task['instance_id']}", "image"])
                return {"argv": args, "patch": patch}

        harness = Harness()
        original = harness.command
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(runner.subprocess, "run", return_value=type("Result", (), {
                    "returncode": 1, "stderr": "No such object"})()):
                result = runner.verify_with_marker(harness, {"instance_id": runner.INSTANCE},
                                                   "diff", root, "marker")
            saved = json.loads((root / "verifier_attempt.json").read_text())
            self.assertEqual(saved["marker"], "marker")
            self.assertIn(f"{runner.MARKER_LABEL}=marker", result["argv"])
            self.assertEqual(result["patch"], "diff")
            self.assertEqual(harness.command, original)


class LiveServiceTests(unittest.TestCase):
    def fixture(self, root: Path):
        service = root / "grpo" / "QATSERVICEV4"
        service.mkdir(parents=True)
        (service / "resident").mkdir()
        task = root / "task_manifest.json"
        argv = ["/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/vllm", "serve",
                str(live.MODEL), "--served-model-name", live.ALIAS, "--host", "127.0.0.1",
                "--port", "8023", "--pipeline-parallel-size", "3", "--max-model-len",
                "32768", "--logprobs-mode", "raw_logprobs", "--max-lora-rank", "32",
                "--no-async-scheduling"]
        (service / "server_config.json").write_text(json.dumps({"argv": argv,
                                                                  "experiment_id": "QATSERVICEV4"}))
        service_unit = "grpo-lab-qatservicev4.service"
        service_manifest = {"id": "QATSERVICEV4", "resource_request": {
            "artifact_root": str(service), "gpu_uuids": sorted(live.UUIDS), "ports": [8023],
            "docker_slots": 0, "timeout_seconds": 7200}}
        (service / "manifest.json").write_text(json.dumps(service_manifest))
        weight_info = (live.MODEL / "model.safetensors").stat()
        preflight = service / "model_full_hash_preflight.json"
        preflight.write_text(json.dumps({"sha256": live.WEIGHT_SHA,
            "path": str(live.MODEL / "model.safetensors"), "device": weight_info.st_dev,
            "inode": weight_info.st_ino, "size_bytes": weight_info.st_size,
            "mtime_ns": weight_info.st_mtime_ns}))
        preflight.chmod(0o600)
        output = root / "episode"
        task_manifest = {"id": "OPENSCIENCEREALTASKV9",
            "status": "independently_reviewed_live_candidate", "command": [
            "/usr/bin/env", "GRPO_LAB_BOUNDED_DOCKER=1", "/home/kd/anaconda3/bin/python3.12",
            str(live.ROOT / "openscience_workstation_lab/adapters/run_one_openscience_v18.py"),
            "--execute", "--output-dir", str(output), "--service-root", str(service),
            "--server-config", str(service / "server_config.json"),
            "--task-manifest", str(task)], "resource_request": {
            "uses_live_service": service_unit, "gpu_uuids": [], "ports": [],
            "physical_gpu_indices": [], "per_gpu_peak_vram_gib_estimate": 1,
            "per_gpu_reserve_gib": 0, "cpu_threads": 8,
            "host_ram_peak_gib_estimate": 32, "host_ram_reserve_gib": 8,
            "disk_free_min_gib": 100, "disk_output_quota_gib": 2,
            "artifact_root": str(root / "task_lease"),
            "docker_slots": 1, "timeout_seconds": 3600},
            "service_binding": {"service_id": "QATSERVICEV4",
                "service_manifest_sha256": live.sha(service / "manifest.json"),
                "source_sha256": {relative: live.sha(live.ROOT / relative)
                    for relative in (
                        "grpo_workstation_lab/orchestration/qatservicev4_promote.py",
                        "grpo_workstation_lab/adapters/qatservicev4_attest.py",
                        "grpo_workstation_lab/adapters/qatservicev4_launcher.py")}}}
        task.write_text(json.dumps(task_manifest))
        workers = []
        for rank, uuid in enumerate(sorted(live.UUIDS)):
            pid = 200 + rank
            receipt = service / "resident" / f"resident-pp{rank}-{pid}.json"
            receipt.write_text(json.dumps({"checkpoint": {"recorded_full_sha256": live.WEIGHT_SHA},
                "max_model_len": 32768,
                "pid": pid, "invocation_id": "a" * 32, "pp_rank": rank,
                "selected_tensors": [{"rank": rank}], "policy_version": "base",
                "quant_config_name": "compressed-tensors", "quant_scheme":
                "vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16.CompressedTensorsWNA16",
                "quant_kernel": "vllm.model_executor.kernels.linear.mixed_precision.marlin.MarlinLinearKernel",
                "packed_dtype": "torch.int32", "scale_dtype": "torch.bfloat16",
                "full_resident_weight_equivalence_verified": False}))
            receipt.chmod(0o600)
            workers.append({"pp_rank": rank, "pid": pid, "gpu_uuid": uuid,
                "start_ticks": 100 + rank, "resident_sha256": live.sha(receipt)})
        attestation = {"status": "live_selected_resident_identity_pass",
            "attestation_limit": "selected_resident_bytes_and_quant_structure_not_full_resident_equivalence",
            "unit": service_unit, "checkpoint_full_sha256_prior_preflight": live.WEIGHT_SHA,
            "checkpoint_full_hash_preflight_sha256": live.sha(preflight),
            "server_config_sha256": live.sha(service / "server_config.json"),
            "service_manifest_sha256": live.sha(service / "manifest.json"),
            "workers": workers, "invocation_id": "a" * 32, "main_pid": 100,
            "main_start_ticks": 55, "control_group": "/user.slice/" + service_unit}
        receipt = service / "pre_request_attestation.json"
        receipt.write_text(json.dumps(attestation))
        receipt.chmod(0o600)
        promotion = service / "promotion.json"
        promotion.write_text(json.dumps({"schema_version": 1, "status": "promoted",
            "unit": service_unit, "invocation_id": "a" * 32, "main_pid": 100,
            "worker_count": 3, "attestation_sha256": live.sha(receipt)}))
        promotion.chmod(0o600)
        state = root / "state.json"
        state.write_text(json.dumps({"active_lab_jobs": [
            {"id": "QATSERVICEV4", "unit": service_unit, "main_pid_at_launch": "100"},
            {"id": "OPENSCIENCEREALTASKV9", "unit": "grpo-lab-opensciencerealtaskv9.service",
             "docker_slots": 1, "main_pid_at_launch": "300"}]}))
        plan = {"service_root": str(service), "output_dir": str(output),
            "service_manifest_sha256": live.sha(service / "manifest.json"),
            "server_config_sha256": live.sha(service / "server_config.json"),
            "service_attestation_sha256": live.sha(receipt), "task_manifest_path": str(task),
            "service_promotion_sha256": live.sha(promotion),
            "task_manifest_sha256": live.sha(task)}
        properties = {"ActiveState": "active", "InvocationID": "a" * 32,
            "MainPID": "100", "ControlGroup": attestation["control_group"],
            "RuntimeMaxUSec": "2h", "ActiveEnterTimestampMonotonic":
            str(time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000)}
        return service, state, plan, properties, argv

    def checks(self, root: Path, state: Path, properties: dict, argv: list[str]):
        from contextlib import ExitStack
        stack = ExitStack()
        task_unit = "grpo-lab-opensciencerealtaskv9.service"
        task_properties = {"ActiveState": "active", "InvocationID": "c" * 32,
                           "MainPID": "300", "ControlGroup": "/user.slice/" + task_unit}
        stack.enter_context(patch.object(live, "SERVICE_ROOT", root / "grpo"))
        stack.enter_context(patch.object(live, "STATE", state))
        stack.enter_context(patch.object(live, "show", side_effect=lambda unit:
                                         task_properties if unit == task_unit else properties))
        stack.enter_context(patch.object(live, "current_pid", return_value=300))
        stack.enter_context(patch.object(live, "current_invocation", return_value="c" * 32))
        stack.enter_context(patch.object(live, "cgroup_members", return_value={100, 200, 201, 202, 300}))
        stack.enter_context(patch.object(live, "start_ticks", side_effect=lambda pid:
                                         55 if pid == 100 else pid - 100))
        stack.enter_context(patch.object(live, "proc_argv", return_value=argv))
        stack.enter_context(patch.object(live, "compute_workers", return_value={
            200 + rank: uuid for rank, uuid in enumerate(sorted(live.UUIDS))}))
        stack.enter_context(patch.object(live, "loopback_listener_owner", return_value=100))
        stack.enter_context(patch.object(live, "expected_selected", side_effect=lambda rank: (
            {"recorded_full_sha256": live.WEIGHT_SHA}, [{"rank": rank}])))
        return stack

    def test_forged_task_lease_pid_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            row = json.loads(state.read_text())
            row["active_lab_jobs"][1]["main_pid_at_launch"] = "999"
            state.write_text(json.dumps(row))
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "task lease differs"):
                live.attest(plan)

    def test_task_unit_invocation_or_cgroup_turnover_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            for override in (
                patch.object(live, "current_invocation", return_value="d" * 32),
                patch.object(live, "current_pid", return_value=301),
                patch.object(live, "cgroup_members", return_value={100, 200, 201, 202}),
            ):
                with self.checks(root, state, properties, argv), override, self.assertRaisesRegex(
                        RuntimeError, "task unit identity changed"):
                    live.attest(plan)

    def test_real_lease_producer_pid_is_consumed_and_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            lease_state = json.loads(state.read_text())
            lease_state["active_lab_jobs"] = lease_state["active_lab_jobs"][:1]
            lease_state["leases"] = []
            state.write_text(json.dumps(lease_state))
            calls = {"launched": False}
            task_unit = "grpo-lab-opensciencerealtaskv9.service"

            def unit_state(unit):
                if unit == task_unit:
                    return ("active", "300") if calls["launched"] else ("inactive", "0")
                return "active", "100"

            def launched(*_args, **_kwargs):
                calls["launched"] = True
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(lease_run, "STATE", state), patch.object(
                    lease_run, "LOCK", root / "lease.lock"), patch.object(
                    lease_run, "unit_state", side_effect=unit_state), patch.object(
                    lease_run, "call", return_value=""), patch.object(
                    lease_run, "snapshot_code", return_value={}), patch.object(
                    lease_run.subprocess, "run", side_effect=launched), patch.object(
                    lease_run.shutil, "disk_usage", return_value=SimpleNamespace(
                        free=500 * 1024**3)), patch.object(lease_run.os, "cpu_count", return_value=128):
                lease_run.launch(Path(plan["task_manifest_path"]))
            produced = json.loads(state.read_text())
            self.assertEqual(produced["active_lab_jobs"][1]["main_pid_at_launch"], "300")
            with self.checks(root, state, properties, argv):
                self.assertEqual(live.attest(plan)["task_owner"]["pid"], 300)
            produced["active_lab_jobs"][1]["main_pid_at_launch"] = "999"
            state.write_text(json.dumps(produced))
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "task lease differs"):
                live.attest(plan)

    def test_real_producer_unit_starts_before_lease_commit_then_handshake_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            initial = json.loads(state.read_text())
            initial["active_lab_jobs"] = initial["active_lab_jobs"][:1]
            initial["leases"] = []
            state.write_text(json.dumps(initial))
            started = threading.Event()
            pending_observed = threading.Event()
            outcome = {}
            task_unit = "grpo-lab-opensciencerealtaskv9.service"
            original_attest = live.attest

            def observed_attest(*args, **kwargs):
                try:
                    return original_attest(*args, **kwargs)
                except live.TaskLeasePending:
                    pending_observed.set()
                    raise

            def consumer():
                try:
                    with self.checks(root, state, properties, argv), patch.object(
                            live, "attest", side_effect=observed_attest):
                        outcome["result"] = live.await_initial_attestation(
                            plan, timeout_seconds=2, poll_seconds=0.01)
                except BaseException as exc:
                    outcome["error"] = repr(exc)

            worker = threading.Thread(target=consumer)

            def unit_state(unit):
                return (("active", "300") if started.is_set() else ("inactive", "0")) \
                    if unit == task_unit else ("active", "100")

            def launched(*_args, **_kwargs):
                started.set()
                worker.start()
                self.assertTrue(pending_observed.wait(1), "consumer did not observe precommit race")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(lease_run, "STATE", state), patch.object(
                    lease_run, "LOCK", root / "lease.lock"), patch.object(
                    lease_run, "unit_state", side_effect=unit_state), patch.object(
                    lease_run, "call", return_value=""), patch.object(
                    lease_run, "snapshot_code", return_value={}), patch.object(
                    lease_run.subprocess, "run", side_effect=launched), patch.object(
                    lease_run.shutil, "disk_usage", return_value=SimpleNamespace(
                        free=500 * 1024**3)), patch.object(lease_run.os, "cpu_count", return_value=128):
                lease_run.launch(Path(plan["task_manifest_path"]))
                worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            self.assertNotIn("error", outcome)
            self.assertEqual(outcome["result"]["task_owner"]["pid"], 300)

    def test_handshake_is_bounded_and_rejects_identity_turnover(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            row = json.loads(state.read_text())
            row["active_lab_jobs"] = row["active_lab_jobs"][:1]
            state.write_text(json.dumps(row))
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "did not arrive within bounded handshake"):
                live.await_initial_attestation(plan, timeout_seconds=0)
            count = {"n": 0}

            def invocation():
                count["n"] += 1
                return "c" * 32 if count["n"] <= 3 else "d" * 32

            with self.checks(root, state, properties, argv), patch.object(
                    live, "current_invocation", side_effect=invocation), patch.object(
                    live.time, "sleep", return_value=None), self.assertRaisesRegex(
                    RuntimeError, "task unit identity changed"):
                live.await_initial_attestation(plan, timeout_seconds=1)

    def test_live_service_and_docker_lease_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            with self.checks(root, state, properties, argv):
                self.assertEqual(live.attest(plan)["invocation_id"], "a" * 32)
                self.assertEqual(live.attest(plan, require_full_lifetime=True)["main_pid"], 100)

    def test_rebooted_v4_diagnostic_manifest_cannot_be_admitted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            task = Path(plan["task_manifest_path"])
            row = json.loads(task.read_text())
            row["status"] = "cpu_diagnostic_only_v4_one_shot_lost_to_reboot_not_launchable"
            task.write_text(json.dumps(row))
            plan["task_manifest_sha256"] = live.sha(task)
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "not approved for live admission"):
                live.attest(plan)

    def test_reviewed_python_prefixed_console_exec_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            command = [str(live.ROOT / "benchmarks/.venv/bin/python"), *argv]
            with self.checks(root, state, properties, command):
                self.assertEqual(live.attest(plan)["service_id"], "QATSERVICEV4")

    def test_service_cap_shorter_than_task_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            properties["RuntimeMaxUSec"] = "1h"
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "runtime cap differs"):
                live.attest(plan, require_full_lifetime=True)

    def test_service_near_expiry_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            properties["ActiveEnterTimestampMonotonic"] = str(
                time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000 - 6_000_000_000)
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "cannot outlive"):
                live.attest(plan, require_full_lifetime=True)

    def test_alias_matched_wrong_live_invocation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            properties["InvocationID"] = "b" * 32
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "invocation changed"):
                live.attest(plan)

    def test_wrong_service_version_is_rejected_before_docker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            service, state, plan, properties, argv = self.fixture(root)
            manifest = service / "manifest.json"
            row = json.loads(manifest.read_text())
            row["id"] = "QATSERVICEV1"
            manifest.write_text(json.dumps(row))
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "service binding differs"):
                live.attest(plan)

    def test_old_v2_v3_service_rejected_before_docker(self):
        for old_id in ("QATSERVICEV2", "QATSERVICEV3"):
            with self.subTest(old_id=old_id), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                service, state, plan, properties, argv = self.fixture(root)
                manifest = service / "manifest.json"
                row = json.loads(manifest.read_text())
                row["id"] = old_id
                manifest.write_text(json.dumps(row))
                with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                        RuntimeError, "service binding differs"):
                    live.attest(plan)

    def test_new_reviewed_service_version_can_bind_without_runner_edit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            service, state, plan, properties, argv = self.fixture(root)
            new_service = service.with_name("QATSERVICEV5")
            service.rename(new_service)
            new_unit = "grpo-lab-qatservicev5.service"
            cgroup = "/user.slice/" + new_unit
            manifest = new_service / "manifest.json"
            row = json.loads(manifest.read_text())
            row["id"] = "QATSERVICEV5"
            row["resource_request"]["artifact_root"] = str(new_service)
            manifest.write_text(json.dumps(row))
            config = new_service / "server_config.json"
            row = json.loads(config.read_text())
            row["experiment_id"] = "QATSERVICEV5"
            config.write_text(json.dumps(row))
            attestation = new_service / "pre_request_attestation.json"
            row = json.loads(attestation.read_text())
            row.update(unit=new_unit, control_group=cgroup,
                       server_config_sha256=live.sha(config),
                       service_manifest_sha256=live.sha(manifest))
            attestation.write_text(json.dumps(row))
            promotion = new_service / "promotion.json"
            row = json.loads(promotion.read_text())
            row.update(unit=new_unit, attestation_sha256=live.sha(attestation))
            promotion.write_text(json.dumps(row))
            for part in ("orchestration/qatservicev5_promote.py",
                         "adapters/qatservicev5_attest.py",
                         "adapters/qatservicev5_launcher.py"):
                source = root / "grpo_workstation_lab" / part
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text("# synthetic reviewed version source\n")
            task = Path(plan["task_manifest_path"])
            row = json.loads(task.read_text())
            command = row["command"]
            command[command.index("--service-root") + 1] = str(new_service)
            command[command.index("--server-config") + 1] = str(config)
            command[command.index("--execute") - 1] = str(
                root / "openscience_workstation_lab/adapters/run_one_openscience_v18.py")
            row["resource_request"]["uses_live_service"] = new_unit
            row["service_binding"] = {"service_id": "QATSERVICEV5",
                "service_manifest_sha256": live.sha(manifest),
                "source_sha256": {f"grpo_workstation_lab/{part}": live.sha(
                    root / "grpo_workstation_lab" / part) for part in (
                    "orchestration/qatservicev5_promote.py",
                    "adapters/qatservicev5_attest.py",
                    "adapters/qatservicev5_launcher.py")}}
            task.write_text(json.dumps(row))
            lease = json.loads(state.read_text())
            lease["active_lab_jobs"][0].update(id="QATSERVICEV5", unit=new_unit)
            state.write_text(json.dumps(lease))
            plan.update(service_root=str(new_service),
                        service_manifest_sha256=live.sha(manifest),
                        server_config_sha256=live.sha(config),
                        service_attestation_sha256=live.sha(attestation),
                        service_promotion_sha256=live.sha(promotion),
                        task_manifest_sha256=live.sha(task))
            properties["ControlGroup"] = cgroup
            with patch.object(live, "ROOT", root), self.checks(root, state, properties, argv):
                self.assertEqual(live.attest(plan)["service_id"], "QATSERVICEV5")

    def test_promotion_hash_missing_or_unlinked_rejected_before_docker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            service, state, plan, properties, argv = self.fixture(root)
            with self.checks(root, state, properties, argv):
                for faulty in ({**plan, "service_promotion_sha256": "0" * 64},
                               {**plan, "service_promotion_sha256": None}):
                    with self.assertRaisesRegex(RuntimeError, "Frozen service"):
                        live.attest(faulty)
            promotion = service / "promotion.json"
            row = json.loads(promotion.read_text())
            row["attestation_sha256"] = "0" * 64
            promotion.write_text(json.dumps(row))
            plan["service_promotion_sha256"] = live.sha(promotion)
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "promotion is absent or not linked"):
                live.attest(plan)

    def test_service_source_pin_drift_rejected_before_docker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            task = Path(plan["task_manifest_path"])
            row = json.loads(task.read_text())
            source = "grpo_workstation_lab/orchestration/qatservicev4_promote.py"
            row["service_binding"]["source_sha256"][source] = "0" * 64
            task.write_text(json.dumps(row))
            plan["task_manifest_sha256"] = live.sha(task)
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "source pin differs"):
                live.attest(plan)

    def test_absent_promotion_receipt_rejected_before_docker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            service, state, plan, properties, argv = self.fixture(root)
            (service / "promotion.json").unlink()
            with self.checks(root, state, properties, argv), self.assertRaises(FileNotFoundError):
                live.attest(plan)

    def test_async_serving_config_is_rejected_before_docker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            service, state, plan, properties, argv = self.fixture(root)
            config = service / "server_config.json"
            row = json.loads(config.read_text())
            row["argv"].remove("--no-async-scheduling")
            config.write_text(json.dumps(row))
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "serving config differs"):
                live.attest(plan)

    def test_absent_task_lease_is_rejected_before_any_docker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            state.write_text(json.dumps({"active_lab_jobs": [{"id": "QATSERVICEV4",
                                                         "unit": "grpo-lab-qatservicev4.service",
                                                         "main_pid_at_launch": "100"}]}))
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "task lease is absent"):
                live.attest(plan)

    def test_service_turnover_after_first_check_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            with self.checks(root, state, properties, argv):
                live.attest(plan)
                properties["MainPID"] = "999"
                with self.assertRaisesRegex(RuntimeError, "invocation changed"):
                    live.attest(plan)

    def test_archived_attestation_without_active_service_lease_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, state, plan, properties, argv = self.fixture(root)
            state.write_text(json.dumps({"active_lab_jobs": []}))
            with self.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "no active shared lease"):
                live.attest(plan)


class VerifierCleanupCaseTests(unittest.TestCase):
    def test_lowercase_absence_keeps_verifier_result(self):
        harness = SimpleNamespace(command=lambda *args, **kwargs: None,
                                  verify=lambda *args: {"resolved": True})
        with tempfile.TemporaryDirectory() as directory, patch.object(
                runner.subprocess, "run", return_value=SimpleNamespace(
                    returncode=1, stderr="Error: no such object: verify-test")):
            result = runner.verify_with_marker(harness, {"instance_id": runner.INSTANCE},
                                               "", Path(directory), "marker")
        self.assertEqual(result, {"resolved": True})

    def test_permission_error_does_not_prove_verifier_absence(self):
        harness = SimpleNamespace(command=lambda *args, **kwargs: None,
                                  verify=lambda *args: {"resolved": True})
        with tempfile.TemporaryDirectory() as directory, patch.object(
                runner.subprocess, "run", return_value=SimpleNamespace(
                    returncode=1, stderr="permission denied")), self.assertRaisesRegex(
                    RuntimeError, "cleanup inspection ambiguous"):
            runner.verify_with_marker(harness, {"instance_id": runner.INSTANCE},
                                      "", Path(directory), "marker")


if __name__ == "__main__":
    unittest.main()
