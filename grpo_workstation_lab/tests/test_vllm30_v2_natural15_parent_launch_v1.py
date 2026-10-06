"""CPU-only checks for the frozen NATURAL15 prospective launch package."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
ADAPTERS = LAB / "adapters"
sys.path.insert(0, str(ADAPTERS))
sys.path.insert(0, str(LAB / "orchestration"))

import vllm30_v2_natural15_resident_launcher_v1 as launcher
from vllm30_v2_natural15_resident_launcher_v1 import argv, plan, verify_sources
import vllm30_v2_natural15_actor_admission_v1 as admission
import vllm30_v2_natural15_actor_v1 as actor_module
from vllm30_v2_natural15_live_witness_v1 import ACTOR_PLAN_SHA
from vllm30_v2_natural4_boot_clock_v1 import process_start_epoch_ns
from lease_run import systemd_command
import vllm30_v2_natural15_monitor_v1 as monitor
import vllm30_v2_natural15_admission_guard_v1 as guard
import vllm30_v2_natural15_parent_launch_v1 as parent
import vllm30_v2_natural15_terminal_v1 as terminal
import vllm30_v2_natural15_promotion_v1 as promotion

OUT = LAB / "experiments/VLLM30V2NATURAL15"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Natural10Package(unittest.TestCase):
    def test_natural15_disables_default_async_without_changing_sampling(self):
        previous = (ADAPTERS / "vllm30_v2_natural13_resident_launcher_v1.py").read_text()
        current = (ADAPTERS / "vllm30_v2_natural15_resident_launcher_v1.py").read_text()
        assert '"--no-async-scheduling"' not in previous
        self.assertEqual(argv().count("--no-async-scheduling"), 1)
        old_argv = __import__("importlib").import_module(
            "vllm30_v2_natural13_resident_launcher_v1").argv()
        self.assertEqual(argv(), old_argv + ["--no-async-scheduling"])
        installed = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm"
        config = (installed / "config/vllm.py").read_text()
        executor = (installed / "v1/executor/multiproc_executor.py").read_text()
        self.assertIn("self.scheduler_config.async_scheduling = True", config)
        self.assertIn("def supports_async_scheduling(cls) -> bool:\n        return True", executor)

    def test_actor_log_staged_before_gpu_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            manifest = json.loads((OUT / "manifest.json").read_text())
            controls = json.loads((OUT / "external_controls_plan.json").read_text())
            class StopBeforeLease:
                calls = 0
                def run(self, command, timeout):
                    self.calls += 1
                    log = artifact / "actor.log"
                    info = log.lstat()
                    self_outer.assertEqual(info.st_size, 0)
                    self_outer.assertEqual(info.st_uid, os.getuid())
                    self_outer.assertEqual(info.st_mode & 0o777, 0o600)
                    raise RuntimeError("bounded CPU lease interception")
            self_outer = self
            ops = StopBeforeLease()
            with self.assertRaisesRegex(RuntimeError, "bounded CPU lease interception"):
                parent.launch_sequence(manifest, controls, ops, artifact)
            self.assertGreaterEqual(ops.calls, 1)

    def test_unsafe_or_reused_actor_log_blocks_lease(self):
        for existing in ("symlink", "regular"):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as tmp:
                artifact = Path(tmp)
                log = artifact / "actor.log"
                if existing == "symlink":
                    log.symlink_to(artifact / "missing")
                else:
                    log.write_bytes(b"stale actor attempt")
                class NoLease:
                    def run(self, command, timeout):
                        raise AssertionError("GPU lease was attempted")
                with self.assertRaises(FileExistsError):
                    parent.launch_sequence({}, {"lease_command": ["lease"]}, NoLease(), artifact)
                self.assertFalse((artifact / "lease_invocation.json").exists())

    def test_staged_log_passes_actor_admission_file_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            for name in ("imports", "capture", "resident"):
                (artifact / name).mkdir(mode=0o700)
            plan = artifact / "actor_control_plan.json"
            plan.write_bytes((OUT / "actor_control_plan.json").read_bytes())
            plan.chmod(0o600)
            with patch.object(admission, "ARTIFACT", artifact):
                with self.assertRaises(FileNotFoundError):
                    admission.check_actor_plan()
                parent.stage_actor_log(artifact)
                checked, digest = admission.check_actor_plan()
            self.assertEqual(checked["id"], "VLLM30V2NATURAL15")
            self.assertEqual(digest, sha(plan))

    def test_fake_http_routes_and_create_only_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            urls = []
            class FakeResponse:
                status = 200
                headers = {"Content-Type": "application/json"}
                def __init__(self, raw): self.raw = raw
                def __enter__(self): return self
                def __exit__(self, *args): return False
                def read(self, length): return self.raw
            def fake_open(request, timeout):
                urls.append(request.full_url)
                if request.full_url.endswith("/tokenize"):
                    return FakeResponse(b'{"tokens":[1],"count":1}')
                if request.full_url.endswith("/v1/chat/completions"):
                    return FakeResponse(b'{"choices":[]}')
                raise AssertionError("wrong route")
            with patch.object(actor_module, "OUT", artifact), patch.object(
                    actor_module.urllib.request, "urlopen", side_effect=fake_open):
                actor_module.post("/tokenize", {"model": "fixture"}, "tokenize")
                actor_module.post("/chat/completions", {"model": "fixture"}, "action")
                with self.assertRaises(FileExistsError):
                    actor_module.post("/tokenize", {"model": "fixture"}, "tokenize")
            self.assertEqual(urls, ["http://127.0.0.1:8023/tokenize",
                                    "http://127.0.0.1:8023/v1/chat/completions"])
            self.assertEqual(json.loads((artifact / "tokenize.http.json").read_text())["status"], 200)

    def test_tokenize_route_is_root_and_chat_remains_v1(self):
        router = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/serve/tokenize/api_router.py"
        source = router.read_text()
        self.assertIn('"/tokenize",', source)
        self.assertIn("app.include_router(router)", source)
        self.assertEqual(actor_module.request_url("/tokenize"),
                         "http://127.0.0.1:8023/tokenize")
        self.assertEqual(actor_module.request_url("/chat/completions"),
                         "http://127.0.0.1:8023/v1/chat/completions")
        with self.assertRaisesRegex(ValueError, "unsupported actor endpoint"):
            actor_module.request_url("/v1/tokenize")

    def test_exact_pins_and_fresh_paths(self):
        p = plan()
        self.assertEqual(p["experiment_id"], "VLLM30V2NATURAL15")
        self.assertEqual(p["artifact_root"], str(OUT))
        self.assertEqual(p["environment"]["PYTHONPATH"].split(":")[0],
                         str(ADAPTERS / "vllm30_v2_activation_site_v5"))
        self.assertEqual(p["environment"]["CUDA_VISIBLE_DEVICES"], "0,1,5")
        self.assertEqual(p["environment"]["TMPDIR"], f"/tmp/grpo-v2n15-u{os.getuid()}")
        self.assertEqual(p["argv"], argv())
        self.assertEqual(p["argv"][p["argv"].index("--max-model-len") + 1], "65536")
        self.assertEqual(p["argv"][p["argv"].index("--pipeline-parallel-size") + 1], "3")
        self.assertEqual(len(p["source_sha256"]), len(set(p["source_sha256"])))
        for relative, expected in p["source_sha256"].items():
            self.assertEqual(sha(ROOT / relative), expected, relative)
        self.assertEqual(verify_sources()["sha256"],
                         "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20")
        self.assertNotIn("NATURAL3", json.dumps(p))

    def test_manifest_controls_and_one_token_task(self):
        m = json.loads((OUT / "manifest.json").read_text())
        c = json.loads((LAB / "configs/vllm30_v2_natural15_contract_v1.json").read_text())
        actor = json.loads((OUT / "actor_control_plan.json").read_text())
        gates = json.loads((OUT / "live_gates_plan.json").read_text())
        x = json.loads((OUT / "external_controls_plan.json").read_text())
        self.assertEqual(m["resource_request"]["timeout_seconds"], 900)
        self.assertEqual(m["resource_request"]["timeout_stop_seconds"], 90)
        self.assertEqual(m["resource_request"]["terminal_reservation_seconds_estimate"], 1000)
        self.assertEqual(c["budget"]["wall_seconds_max"], 1000)
        self.assertEqual(c["budget"]["reserved_rtx5090_gpu_seconds_max"], 3000)
        self.assertEqual(x["gpu_systemd_command"], systemd_command(m))
        self.assertIn("--property=TimeoutStopSec=90", x["gpu_systemd_command"])
        self.assertEqual(x["terminal_reservation"]["reserved_rtx5090_gpu_seconds_estimate"], 3000)
        for support in ("monitor_command", "telemetry_command"):
            self.assertIn("--property=MemorySwapMax=0", x[support])
        self.assertEqual(m["resource_request"]["physical_gpu_indices"], [0, 1, 5])
        self.assertEqual(m["resource_request"]["per_gpu_reserve_gib"], 2)
        self.assertEqual(m["resource_request"]["docker_slots"], 0)
        self.assertEqual(c["task_number"], 5)
        self.assertEqual(c["budget"]["natural_generated_tokens_max"], 1)
        self.assertEqual(c["budget"]["memory_swap_max_bytes"], 0)
        self.assertEqual(actor["one_actor_no_retry"], True)
        self.assertEqual(actor["all_pp_native_finish_required"], True)
        self.assertEqual(actor["resident_promotion_cutoff_seconds"], 300)
        self.assertEqual(actor["actor_runtime_seconds_max"], 360)
        self.assertEqual(actor["server_monitor_stop_seconds"], 895)
        self.assertEqual(x["manifest_sha256"], sha(OUT / "manifest.json"))
        self.assertEqual(x["live_gates_sha256"], sha(OUT / "live_gates_plan.json"))
        self.assertEqual(x["admission_guard_source_sha256"],
                         sha(ADAPTERS / "vllm30_v2_natural15_admission_guard_v1.py"))
        self.assertEqual(gates["actor_admission_command"][1],
                         str(ADAPTERS / "vllm30_v2_natural15_admission_guard_v1.py"))
        self.assertEqual(gates["actor_admission_target_command"][1],
                         str(ADAPTERS / "vllm30_v2_natural15_actor_admission_v1.py"))
        self.assertEqual(x["monitor_source_sha256"],
                         sha(LAB / "orchestration/vllm30_v2_natural15_monitor_v1.py"))
        self.assertEqual(gates["witness_source_sha256"],
                         sha(ADAPTERS / "vllm30_v2_natural15_live_witness_v1.py"))
        self.assertEqual(gates["admission_source_sha256"],
                         sha(ADAPTERS / "vllm30_v2_natural15_actor_admission_v1.py"))
        self.assertEqual(ACTOR_PLAN_SHA, sha(OUT / "actor_control_plan.json"))
        self.assertEqual(admission.ACTOR_PLAN_SHA, ACTOR_PLAN_SHA)
        for command in (x["gpu_systemd_command"], x["monitor_command"],
                        x["telemetry_command"], actor["argv"], gates["pre_command"],
                        gates["post_command"]):
            self.assertIn("natural15", " ".join(command).lower())
            self.assertNotIn("natural3", " ".join(command).lower())
        self.assertEqual(x["telemetry_command"][-2:], ["--interval-seconds", "5"])
        self.assertEqual(x["short_tmpdir_cleanup_command"][-1], "--cleanup")

    def test_pre_attestation_failure_blocks_actor(self):
        with patch.object(admission, "check_actor_plan", return_value=({"id": "VLLM30V2NATURAL15"}, "hash")):
            with self.assertRaisesRegex(ValueError, "resident or actor/service unit identity differs"):
                admission.admit(pre={"status": "failed"}, properties={}, members=set(),
                                processes={}, actor_state="inactive", ss_output="", gpu_csv="",
                                health_status=200, models_status=200, models={}, monotonic_now=0)
        self.assertFalse((OUT / "actor_start.json").exists())
        self.assertFalse((OUT / "actor_admission.json").exists())

    def test_changed_pinned_source_fails_before_launch(self):
        with patch.object(launcher, "sha256", return_value="0" * 64):
            with self.assertRaisesRegex(RuntimeError, "pinned source changed"):
                launcher.plan()
        self.assertFalse((OUT / "server_config.json").exists())

    def test_parent_control_and_create_only_receipt_order(self):
        _, controls = parent.preflight()
        self.assertEqual(controls["parent_launch_helper_source_sha256"],
                         sha(LAB / "orchestration/vllm30_v2_natural15_parent_launch_v1.py"))
        self.assertEqual(controls["lease_command"][-1],
                         "grpo_workstation_lab/experiments/VLLM30V2NATURAL15/manifest.json")
        self.assertEqual(parent.controls_digest(controls),
                         parent.FROZEN_CONTROLS_DIGEST)
        self.assertEqual(parent.canonical_digest(controls["monitor_command"]),
                         parent.FROZEN_MONITOR_COMMAND_SHA256)
        self.assertEqual(parent.canonical_digest(controls["telemetry_command"]),
                         parent.FROZEN_TELEMETRY_COMMAND_SHA256)

    def test_mutated_support_command_fails_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            manifest = json.loads((OUT / "manifest.json").read_text())
            manifest["resource_request"]["artifact_root"] = str(artifact)
            (artifact / "manifest.json").write_text(json.dumps(manifest))
            controls = json.loads((OUT / "external_controls_plan.json").read_text())
            controls["manifest_sha256"] = sha(artifact / "manifest.json")
            controls["monitor_command"][-1] = "/bin/true"
            (artifact / "external_controls_plan.json").write_text(json.dumps(controls))
            with patch.object(parent, "OUT", artifact):
                with self.assertRaisesRegex(RuntimeError, "parent launch control differs"):
                    parent.preflight()

    def test_pre_support_faults_cleanup_or_record_unresolved(self):
        manifest = json.loads((OUT / "manifest.json").read_text())
        controls = json.loads((OUT / "external_controls_plan.json").read_text())
        for fault in ("mismatch_launch", "missing_launch", "malformed_launch",
                      "receipt_write", "receipt_read", "malformed_stdout",
                      "stale_identity", "support_state_write"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp:
                artifact = Path(tmp)
                local_manifest = json.loads(json.dumps(manifest))
                local_manifest["resource_request"]["artifact_root"] = str(artifact)
                (artifact / "manifest.json").write_text(json.dumps(local_manifest))
                class FakeOps:
                    def __init__(self):
                        self.stopped = []
                        self.active = True
                    def run(self, command, timeout):
                        if command == controls["lease_command"]:
                            launch = {"argv": controls["gpu_systemd_command"],
                                      "returncode": 0,
                                      "stderr": "Running as unit: x; invocation ID: " + "a" * 32,
                                      "source_sha256": {
                                          "grpo_workstation_lab/experiments/VLLM30V2NATURAL15/manifest.json":
                                          sha(artifact / "manifest.json")}}
                            if fault == "mismatch_launch":
                                launch["argv"] = ["wrong", "command"]
                            if fault != "missing_launch":
                                (artifact / "launch.json").write_text(
                                    "not json" if fault == "malformed_launch" else json.dumps(launch))
                            row = {"id": "VLLM30V2NATURAL15", "unit": parent.UNIT,
                                   "artifact_root": str(artifact),
                                   "gpu_uuids": local_manifest["resource_request"]["gpu_uuids"],
                                   "timeout_seconds": 900, "main_pid_at_launch": "1234"}
                            stdout = "invalid json" if fault == "malformed_stdout" else json.dumps(row)
                            return subprocess.CompletedProcess(command, 0, stdout, "")
                        if command[:3] == ["systemctl", "--user", "stop"]:
                            self.stopped.append(command[3])
                            self.active = False
                            return subprocess.CompletedProcess(command, 0, "", "")
                        raise AssertionError("support must not start during pre-support fault")
                    def show(self, unit):
                        return {"ActiveState": "active" if self.active else "inactive",
                                "InvocationID": "f" * 32 if fault == "stale_identity" else "a" * 32,
                                "MainPID": "1234", "ControlGroup": "/user.slice/" + unit}
                ops = FakeOps()
                real_create = parent.create_json
                real_update = parent.update_json
                real_sha = parent.sha
                def create(path, data):
                    if fault == "receipt_write" and path.name == "lease_invocation.json":
                        raise OSError("injected receipt write failure")
                    return real_create(path, data)
                update_count = 0
                def update(path, data):
                    nonlocal update_count
                    update_count += 1
                    if fault == "support_state_write" and update_count == 1:
                        raise OSError("injected support-state write failure")
                    return real_update(path, data)
                def sha_checked(path):
                    if fault == "receipt_read" and path.name == "lease_invocation.json":
                        raise OSError("injected receipt read failure")
                    return real_sha(path)
                with patch.object(parent, "create_json", side_effect=create), \
                     patch.object(parent, "update_json", side_effect=update), \
                     patch.object(parent, "sha", side_effect=sha_checked):
                    with self.assertRaises(Exception):
                        parent.launch_sequence(local_manifest, controls, ops, artifact)
                if fault in ("stale_identity", "missing_launch", "malformed_launch"):
                    self.assertEqual(ops.stopped, [])
                else:
                    self.assertEqual(ops.stopped, [parent.UNIT])
                saved = json.loads((artifact / "parent_support_launch.json").read_text())
                self.assertEqual(saved["status"], "post_lease_failure")
                if fault in ("stale_identity", "missing_launch", "malformed_launch"):
                    self.assertIn("unresolved_live_lease", saved)
                self.assertNotIn("monitor", saved["support"])

    def test_stale_unit_identity_is_never_stopped(self):
        class StaleOps:
            def __init__(self):
                self.commands = []
            def show(self, unit):
                return {"ActiveState": "active", "InvocationID": "f" * 32,
                        "MainPID": "999", "ControlGroup": "/user.slice/" + unit}
            def run(self, command, timeout):
                self.commands.append(command)
                raise AssertionError("foreign unit must not be stopped")
        ops = StaleOps()
        with self.assertRaisesRegex(RuntimeError, "exact unit identity differs"):
            parent.stop_owned(ops, {"unit": parent.UNIT,
                                   "invocation_id": "a" * 32, "main_pid": 1234}, 100)
        self.assertEqual(ops.commands, [])

    def test_parent_success_and_support_failure_cleanup(self):
        manifest = json.loads((OUT / "manifest.json").read_text())
        controls = json.loads((OUT / "external_controls_plan.json").read_text())
        for mode in ("success", "telemetry_return_failure", "monitor_timeout",
                     "telemetry_timeout", "monitor_identity", "telemetry_identity",
                     "monitor_health", "telemetry_health"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                artifact = Path(tmp)
                local_manifest = json.loads(json.dumps(manifest))
                local_manifest["resource_request"]["artifact_root"] = str(artifact)
                (artifact / "manifest.json").write_text(json.dumps(local_manifest))
                class FakeOps:
                    def __init__(self):
                        self.calls=[]
                        self.units={}
                        self.shows={}
                    def run(self, command, timeout):
                        self.calls.append(command)
                        if command == controls["lease_command"]:
                            self.units[parent.UNIT] = self.row(parent.UNIT, "a"*32, 1234)
                            launch={"argv":controls["gpu_systemd_command"],"returncode":0,
                                "stderr":"Running as unit: x; invocation ID: "+"a"*32,
                                "source_sha256":{"grpo_workstation_lab/experiments/VLLM30V2NATURAL15/manifest.json":sha(artifact/"manifest.json")}}
                            (artifact/"launch.json").write_text(json.dumps(launch))
                            receipt={"id":"VLLM30V2NATURAL15","unit":parent.UNIT,
                                "artifact_root":str(artifact),"gpu_uuids":local_manifest["resource_request"]["gpu_uuids"],
                                "timeout_seconds":900,"main_pid_at_launch":"1234"}
                            return subprocess.CompletedProcess(command,0,json.dumps(receipt)+"\n","")
                        if command == controls["monitor_command"]:
                            self.assert_receipt(artifact)
                            assert json.loads((artifact/"parent_support_launch.json").read_text())["support"]["monitor"]["status"]=="spawn_attempted"
                            unit="grpo-lab-vllm30v2natural15-monitor.service"
                            self.units[unit]=self.row(unit,"b"*32,2345)
                            if mode=="monitor_timeout":
                                raise subprocess.TimeoutExpired(command,15)
                            return subprocess.CompletedProcess(command,0,"","Running as unit: x; invocation ID: "+"b"*32)
                        if command == controls["telemetry_command"]:
                            self.assert_receipt(artifact)
                            assert json.loads((artifact/"parent_support_launch.json").read_text())["support"]["telemetry"]["status"]=="spawn_attempted"
                            if mode=="telemetry_return_failure":
                                return subprocess.CompletedProcess(command,1,"","telemetry rejected")
                            unit="grpo-lab-vllm30v2natural15-telemetry.service"
                            self.units[unit]=self.row(unit,"c"*32,3456)
                            if mode=="telemetry_timeout":
                                raise subprocess.TimeoutExpired(command,15)
                            return subprocess.CompletedProcess(command,0,"","Running as unit: x; invocation ID: "+"c"*32)
                        if command[:3]==["systemctl","--user","stop"]:
                            unit=command[3];self.units[unit]["ActiveState"]="inactive"
                            return subprocess.CompletedProcess(command,0,"","")
                        raise AssertionError(command)
                    def row(self,unit,invocation,pid):
                        return {"ActiveState":"active","InvocationID":invocation,"MainPID":str(pid),
                                "ControlGroup":"/user.slice/"+unit}
                    def show(self,unit):
                        self.shows[unit]=self.shows.get(unit,0)+1
                        row=self.units[unit].copy()
                        if mode=="monitor_identity" and unit.endswith("-monitor.service"):
                            row["InvocationID"]="f"*32
                        if mode=="telemetry_identity" and unit.endswith("-telemetry.service"):
                            row["InvocationID"]="f"*32
                        if mode=="monitor_health" and unit.endswith("-monitor.service") and self.shows[unit]>1:
                            row["ActiveState"]="inactive"
                            self.units[unit]["ActiveState"]="inactive"
                        if mode=="telemetry_health" and unit.endswith("-telemetry.service") and self.shows[unit]>1:
                            row["ActiveState"]="inactive"
                            self.units[unit]["ActiveState"]="inactive"
                        return row
                    def assert_receipt(self,artifact):
                        assert (artifact/"lease_invocation.json").is_file()
                        assert json.loads((artifact/"lease_invocation.json").read_text())["returncode"]==0
                ops=FakeOps()
                if mode!="success":
                    with self.assertRaises(Exception):
                        parent.launch_sequence(local_manifest,controls,ops,artifact)
                    self.assertEqual(ops.units[parent.UNIT]["ActiveState"],"inactive")
                    saved=json.loads((artifact/"parent_support_launch.json").read_text())
                    self.assertEqual(saved["status"],"post_lease_failure")
                    if mode in ("monitor_timeout","telemetry_timeout","monitor_identity","telemetry_identity"):
                        expected="monitor" if mode.startswith("monitor") else "telemetry"
                        self.assertTrue(any(row["kind"]==expected for row in saved["unresolved_support"]))
                        self.assertEqual(ops.units[f"grpo-lab-vllm30v2natural15-{expected}.service"]["ActiveState"],"active")
                    if mode in ("telemetry_timeout","telemetry_identity","telemetry_return_failure"):
                        self.assertEqual(ops.units["grpo-lab-vllm30v2natural15-monitor.service"]["ActiveState"],"inactive")
                    unresolved={row["unit"] for row in saved.get("unresolved_support",[])}
                    unresolved.update([parent.UNIT] if "unresolved_live_lease" in saved else [])
                    for unit, properties in ops.units.items():
                        if properties["ActiveState"]=="active":
                            self.assertIn(unit,unresolved)
                else:
                    row=parent.launch_sequence(local_manifest,controls,ops,artifact)
                    self.assertEqual(row["status"],"supports_active")
                    self.assertEqual(ops.units[parent.UNIT]["ActiveState"],"active")
                self.assertEqual(json.loads((artifact/"launch.json").read_text())["returncode"],0)
                with self.assertRaises(FileExistsError):
                    parent.create_json(artifact/"lease_invocation.json",{})

    def test_live_source_closure_and_parent_admission_guard(self):
        gates = monitor.require_gate_sources()
        self.assertEqual(sha(OUT / "live_gates_plan.json"), monitor.FROZEN_GATES_SHA256)
        target, raw = guard.checked_admission_bytes(OUT / "actor_admission.json")
        self.assertEqual(target, ADAPTERS / "vllm30_v2_natural15_actor_admission_v1.py")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), gates["admission_source_sha256"])
        with patch.object(monitor, "sha", side_effect=lambda p: "0" * 64 if p.name ==
                          "vllm30_v2_natural15_live_witness_v1.py" else sha(p)):
            with self.assertRaisesRegex(RuntimeError, "gate source changed"):
                monitor.require_gate_sources()
        with patch.object(monitor, "sha", side_effect=lambda p: "0" * 64 if p.name ==
                          "vllm30_v2_natural15_actor_admission_v1.py" else sha(p)):
            with self.assertRaisesRegex(RuntimeError, "gate source changed"):
                monitor.require_gate_sources()

    def test_checked_bytes_reject_mismatch_and_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.py"
            source.write_bytes(b"print('trusted')\n")
            digest = sha(source)
            self.assertEqual(guard.read_checked(source, digest), source.read_bytes())
            source.write_bytes(b"print('changed')\n")
            with self.assertRaisesRegex(RuntimeError, "SHA differs"):
                guard.read_checked(source, digest)
            link = Path(tmp) / "link.py"
            link.symlink_to(source)
            with self.assertRaises(OSError):
                guard.read_checked(link, sha(source))

    def test_clock_repair_and_legacy_lease_command(self):
        witness = (ADAPTERS / "vllm30_v2_natural15_live_witness_v1.py").read_text()
        self.assertIn("time.clock_gettime_ns(7)", witness)
        self.assertIn("vllm30_v2_natural4_boot_clock_v1", witness)
        self.assertTrue(callable(process_start_epoch_ns))
        manifest = json.loads((OUT / "manifest.json").read_text())
        legacy = json.loads(json.dumps(manifest))
        del legacy["resource_request"]["timeout_stop_seconds"]
        self.assertNotIn("TimeoutStopSec", " ".join(systemd_command(legacy)))
        for bad in (True, 0, -1, 601, 90.0, "90"):
            legacy["resource_request"]["timeout_stop_seconds"] = bad
            with self.assertRaises(ValueError):
                systemd_command(legacy)


class AutomaticActorTests(unittest.TestCase):
    def fixture(self, folder: Path):
        out = folder / "VLLM30V2NATURAL15"
        out.mkdir()
        (out / "monitor_receipts").mkdir()
        (out / "resident_promotion.json").write_text("{}")
        (out / "actor_control_plan.json").write_bytes((OUT / "actor_control_plan.json").read_bytes())
        gates = json.loads((OUT / "live_gates_plan.json").read_text())
        gates["actor_admission_command"][-1] = str(out / "actor_admission.json")
        return out, gates

    def test_promotion_readiness_blocks_early_admission(self):
        with tempfile.TemporaryDirectory() as folder:
            out, gates = self.fixture(Path(folder))
            (out / "resident_promotion.json").unlink()
            with patch.object(monitor, "OUT", out), patch.object(
                    monitor, "require_gate_sources", return_value=gates), patch.object(
                    monitor.subprocess, "run") as run:
                self.assertTrue(monitor.Monitor().actor_launch_state(
                    invocation="a" * 32, pid=100, start=1000, elapsed=100))
                run.assert_not_called()

    def test_all_rank_promotion_rejects_stale_worker_and_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            resident_dir = out / "resident"; resident_dir.mkdir()
            workers = {}
            pre_workers = []
            for rank, uuid in enumerate(promotion.UUIDS):
                pid = 200 + rank
                row = {"pid":pid,"pp_rank":rank,"invocation_id":"a"*32,
                       "boot_id":"boot","loaded_lora_adapter_ids":[],"policy_version":"base"}
                path = resident_dir / f"resident-pp{rank}-{pid}.json"
                path.write_text(json.dumps(row));path.chmod(0o600)
                pre_workers.append({"pp_rank":rank,"gpu_uuid":uuid,"pid":pid,
                    "start_ticks":1000+rank,"boot_id":"boot","resident_sha256":sha(path)})
                workers[uuid] = [{"pid":pid,"start_ticks":1000+rank}]
            pre = {"status":"live_selected_resident_identity_pass","phase":"pre_request",
                   "unit":promotion.UNIT,"invocation_id":"a"*32,"main_pid":100,
                   "main_start_ticks":999,"workers":pre_workers}
            path = out / "pre_request_attestation.json"
            path.write_text(json.dumps(pre));path.chmod(0o600)
            args = {"invocation":"a"*32,"main_pid":100,"main_start_ticks":999,
                    "elapsed_seconds":100,"workers":workers,"out":out}
            row = promotion.eligible(**args)
            promotion.write_promotion(row,out=out)
            promotion.verify_promotion(invocation="a"*32,main_pid=100,
                main_start_ticks=999,workers=workers,out=out)
            stale = json.loads(json.dumps(workers))
            stale[promotion.UUIDS[1]][0]["start_ticks"] += 1
            with self.assertRaisesRegex(ValueError,"rank/GPU/start"):
                promotion.verify_promotion(invocation="a"*32,main_pid=100,
                    main_start_ticks=999,workers=stale,out=out)
            pre["workers"][0]["resident_sha256"] = "0"*64
            path.write_text(json.dumps(pre))
            with self.assertRaises(ValueError):
                promotion.verify_promotion(invocation="a"*32,main_pid=100,
                    main_start_ticks=999,workers=workers,out=out)

    def test_automatic_admission_launch_once_and_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            out, gates = self.fixture(Path(folder))
            m = monitor.Monitor()
            m.receipts = out / "monitor_receipts"
            actor_cgroup = (f"/user.slice/user-{os.getuid()}.slice/"
                            f"user@{os.getuid()}.service/app.slice/{monitor.ACTOR_UNIT}")
            inactive = {"ActiveState": "inactive"}
            active = {"ActiveState": "active", "InvocationID": "b" * 32,
                      "MainPID": "123", "ControlGroup": actor_cgroup}
            def command(argv, **kwargs):
                if argv == gates["actor_admission_command"]:
                    (out / "actor_admission.json").write_text("{}")
                    return subprocess.CompletedProcess(argv, 0, "admitted", "")
                return subprocess.CompletedProcess(argv, 0, "", "invocation ID: " + "b" * 32)
            with patch.object(monitor, "OUT", out), patch.object(
                    monitor, "require_gate_sources", return_value=gates), patch.object(
                    m, "actor_start_state", return_value=True), patch.object(
                    m, "actor_properties", side_effect=[inactive, active, active]), patch.object(
                    m.system, "identity", return_value=456), patch.object(
                    monitor.subprocess, "run", side_effect=command) as run, patch.object(
                    monitor.time, "monotonic", return_value=1000):
                self.assertTrue(m.actor_launch_state(invocation="a" * 32,
                    pid=100, start=900 * os.sysconf("SC_CLK_TCK"), elapsed=100))
                self.assertEqual(run.call_count, 2)
                self.assertTrue((out / "monitor_receipts/actor_launch.json").exists())
                self.assertTrue(m.actor_launch_state(invocation="a" * 32,
                    pid=100, start=900 * os.sysconf("SC_CLK_TCK"), elapsed=101))
                self.assertEqual(run.call_count, 2)

    def test_interrupted_attempt_cannot_spawn_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            out, gates = self.fixture(Path(folder))
            monitor.create_receipt(out / "monitor_receipts/admission_attempt.json", {
                "server_invocation_id": "a" * 32, "server_main_pid": 100,
                "server_main_start_ticks": 1000})
            m = monitor.Monitor()
            m.receipts = out / "monitor_receipts"
            with patch.object(monitor, "OUT", out), patch.object(
                    monitor, "require_gate_sources", return_value=gates), patch.object(
                    m, "stop") as stop, patch.object(monitor.subprocess, "run") as run:
                self.assertFalse(m.actor_launch_state(invocation="a" * 32,
                    pid=100, start=1000, elapsed=100))
                stop.assert_called_once_with("actor_admission_interrupted_no_retry")
                run.assert_not_called()

    def test_same_command_race_without_returned_invocation_is_unresolved(self):
        with tempfile.TemporaryDirectory() as folder:
            out, _ = self.fixture(Path(folder))
            (out / "actor_admission.json").write_text("{}")
            attempt = out / "monitor_receipts/actor_launch_attempt.json"
            monitor.create_receipt(attempt, {"server_invocation_id": "a" * 32,
                                    "actor_admission_sha256": sha(out / "actor_admission.json"),
                                    "command_sha256":hashlib.sha256(json.dumps(json.loads(
                                        (out / "actor_control_plan.json").read_text())["argv"]).encode()).hexdigest()})
            m = monitor.Monitor()
            m.receipts = out / "monitor_receipts"
            m.binding = ("a" * 32, "/server", 100, 1000)
            actor_cgroup = (f"/user.slice/user-{os.getuid()}.slice/"
                            f"user@{os.getuid()}.service/app.slice/{monitor.ACTOR_UNIT}")
            props = {"ActiveState": "active", "InvocationID": "b" * 32,
                     "MainPID": "123", "ControlGroup": actor_cgroup}
            # Even a byte-identical actor command does not prove which
            # systemd-run operation created this invocation.
            with patch.object(monitor, "OUT", out), patch.object(m.system,
                    "properties", return_value={"ActiveState":"active","InvocationID":"a"*32,
                                                "ControlGroup":"/server","MainPID":"100"}), patch.object(
                    m.system, "identity", side_effect=lambda pid,cgroup: 1000 if pid == 100 else 1234), patch.object(
                    m.system, "stop"), patch.object(m, "actor_properties", return_value=props), patch.object(
                    monitor.subprocess, "run") as run:
                m.stop("actor_launch_timeout_no_retry")
                run.assert_not_called()
                self.assertFalse((out / "monitor_receipts/actor_launch.json").exists())
                self.assertTrue((out / "monitor_receipts/actor_cleanup_unresolved.json").exists())
            # A returned invocation permits exact ownership recovery.
            (out / "monitor_receipts/stop.json").unlink()
            (out / "monitor_receipts/actor_cleanup_unresolved.json").unlink()
            (out / "monitor_receipts/actor_launch_terminal.json").write_text(json.dumps({
                "invocation_id":"a"*32,"returncode":0,
                "stderr":"invocation ID: " + "b"*32}))
            with patch.object(monitor, "OUT", out), patch.object(m.system,
                    "properties", return_value={"ActiveState":"active","InvocationID":"a"*32,
                                                "ControlGroup":"/server","MainPID":"100"}), patch.object(
                    m.system, "identity", side_effect=lambda pid,cgroup: 1000 if pid == 100 else 1234), patch.object(
                    m.system, "stop"), patch.object(m, "actor_properties",
                    side_effect=[props,props,props,{"ActiveState":"inactive","InvocationID":"b"*32}]), patch.object(
                    monitor.subprocess, "run", return_value=subprocess.CompletedProcess([],0,"","")) as run:
                m.stop("actor_launch_timeout_no_retry")
                self.assertEqual(run.call_count,1)
                self.assertTrue((out / "monitor_receipts/actor_launch.json").exists())

    def test_ambiguous_actor_restart_never_spawns_again(self):
        with tempfile.TemporaryDirectory() as folder:
            out, gates = self.fixture(Path(folder))
            (out / "actor_admission.json").write_text("{}")
            receipts = out / "monitor_receipts"
            monitor.create_receipt(receipts / "admission_attempt.json", {
                "server_invocation_id":"a"*32,"server_main_pid":100,
                "server_main_start_ticks":1000})
            monitor.create_receipt(receipts / "actor_launch_attempt.json", {
                "server_invocation_id":"a"*32,
                "actor_admission_sha256":sha(out / "actor_admission.json"),
                "command_sha256":hashlib.sha256(json.dumps(json.loads(
                    (out / "actor_control_plan.json").read_text())["argv"]).encode()).hexdigest()})
            m = monitor.Monitor();m.receipts = receipts
            with patch.object(monitor,"OUT",out), patch.object(monitor,
                    "require_gate_sources",return_value=gates), patch.object(m,
                    "actor_start_state",return_value=True), patch.object(m,
                    "actor_properties",return_value={"ActiveState":"active",
                        "InvocationID":"b"*32,"MainPID":"123"}), patch.object(m,
                    "stop") as stop, patch.object(monitor.subprocess,"run") as run:
                self.assertFalse(m.actor_launch_state(invocation="a"*32,
                    pid=100,start=1000,elapsed=100))
                stop.assert_called_once_with("actor_launch_interrupted_no_retry")
                run.assert_not_called()
                self.assertTrue((receipts / "actor_cleanup_unresolved.json").exists())

    def test_delayed_create_cannot_clear_ambiguous_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            out, _ = self.fixture(Path(folder))
            (out / "actor_admission.json").write_text("{}")
            receipts = out / "monitor_receipts"
            monitor.create_receipt(receipts / "actor_launch_attempt.json", {
                "server_invocation_id":"a"*32,
                "actor_admission_sha256":sha(out / "actor_admission.json"),
                "command_sha256":hashlib.sha256(json.dumps(json.loads(
                    (out / "actor_control_plan.json").read_text())["argv"]).encode()).hexdigest()})
            m = monitor.Monitor();m.receipts = receipts
            with patch.object(monitor,"OUT",out), patch.object(m,"actor_properties",
                    return_value={"ActiveState":"inactive","InvocationID":""}), patch.object(
                    monitor.subprocess,"run") as run:
                m.recover_actor_launch("a"*32)
                run.assert_not_called()
            self.assertTrue((receipts / "actor_cleanup_unresolved.json").exists())
            self.assertFalse((receipts / "actor_launch_recovery.json").exists())
            (receipts / "unit.json").write_text(json.dumps({"unit":terminal.SERVICE,
                "invocation_id":"a"*32,"main_pid":100}))
            (receipts / "stop.json").write_text(json.dumps({"status":"stopped",
                "invocation_id":"a"*32}))
            with self.assertRaisesRegex(ValueError,"unresolved"):
                terminal.check(artifact=out,show=lambda unit:{"ActiveState":"inactive",
                    "InvocationID":""},cgroup_empty=lambda unit:True)

    def test_terminal_gate_rejects_unresolved_and_changed_invocation(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            receipts = out / "monitor_receipts"; receipts.mkdir()
            (receipts / "unit.json").write_text(json.dumps({"unit":terminal.SERVICE,
                "invocation_id":"a"*32,"main_pid":100}))
            (receipts / "stop.json").write_text(json.dumps({"status":"stopped",
                "invocation_id":"a"*32}))
            shown = lambda unit: {"ActiveState":"inactive","InvocationID":"a"*32 if unit==terminal.SERVICE else ""}
            self.assertEqual(terminal.check(artifact=out,show=shown,
                cgroup_empty=lambda unit:True)["status"],"owned_units_terminal")
            (receipts / "actor_cleanup_unresolved.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"unresolved"):
                terminal.check(artifact=out,show=shown,cgroup_empty=lambda unit:True)
            (receipts / "actor_cleanup_unresolved.json").unlink()
            with self.assertRaisesRegex(ValueError,"invocation changed"):
                terminal.check(artifact=out,show=lambda unit:{"ActiveState":"inactive",
                    "InvocationID":"c"*32},cgroup_empty=lambda unit:True)

    def test_actor_gc_after_exact_join_and_unsafe_replacements(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            receipts = out / "monitor_receipts"; receipts.mkdir(mode=0o700)
            server_inv = "a" * 32
            actor_inv = "b" * 32
            actor_pid = 999999991
            cgroup = (f"/user.slice/user-{os.getuid()}.slice/"
                      f"user@{os.getuid()}.service/app.slice/{monitor.ACTOR_UNIT}")
            def saved(path, row):
                path.write_text(json.dumps(row))
                path.chmod(0o600)
            admission = out / "actor_admission.json"
            saved(admission, {"status": "pre_actor_admitted"})
            admission_sha = sha(admission)
            launch = receipts / "actor_launch.json"
            saved(launch, {"server_invocation_id": server_inv,
                           "actor_admission_sha256": admission_sha,
                           "actor_invocation_id": actor_inv, "actor_pid": actor_pid,
                           "actor_start_ticks": 1234, "actor_cgroup": cgroup})
            saved(out / "actor_start.json", {
                "event": "actor_started_before_500s", "unit": monitor.ACTOR_UNIT,
                "server_invocation_id": server_inv, "actor_invocation_id": actor_inv,
                "actor_pid": actor_pid, "actor_admission_sha256": admission_sha,
                "server_main_pid": 100, "server_main_start_ticks": 5678})
            saved(out / "natural_join.json", {"result": {
                "status": "complete_neutral_density", "generated_token_ids": [100]}})
            saved(receipts / "actor_launch_terminal.json", {
                "invocation_id": server_inv, "returncode": 0,
                "stderr": f"Running as unit: {monitor.ACTOR_UNIT}; invocation ID: {actor_inv}\n"})
            saved(receipts / "actor_launch_attempt.json", {
                "server_invocation_id": server_inv, "actor_admission_sha256": admission_sha,
                "server_main_pid": 100, "server_main_start_ticks": 5678})
            m = monitor.Monitor(); m.receipts = receipts
            done = {"ActiveState": "inactive", "InvocationID": "",
                    "MainPID": "0", "ControlGroup": "", "Result": "success"}
            with patch.object(monitor, "OUT", out), patch.object(
                    monitor, "actor_cgroup_empty", return_value=True), patch.object(
                    monitor, "actor_pid_start_ticks", return_value=None), patch.object(
                    m, "actor_properties", return_value=done):
                m.verify_actor_launch(launch, server_inv)  # Exact actor finished, then GC'd.
                m.stop_owned_actor(server_inv)  # Already terminal: never stops another unit.
                for changed in (
                    {**done, "ActiveState": "active", "InvocationID": "c" * 32,
                     "MainPID": "999", "ControlGroup": cgroup},
                    {**done, "InvocationID": "c" * 32},
                    {**done, "Result": "exit-code"},
                ):
                    with self.subTest(changed=changed), patch.object(
                            m, "actor_properties", return_value=changed):
                        with self.assertRaises(ValueError):
                            m.verify_actor_launch(launch, server_inv)
                with patch.object(monitor, "actor_pid_start_ticks", return_value=1234):
                    with self.assertRaisesRegex(ValueError, "still alive"):
                        m.verify_actor_launch(launch, server_inv)
                with patch.object(monitor, "actor_cgroup_empty", return_value=False):
                    with self.assertRaisesRegex(ValueError, "still has processes"):
                        m.verify_actor_launch(launch, server_inv)
                active_owned = {"ActiveState": "active", "InvocationID": actor_inv,
                                "MainPID": str(actor_pid), "ControlGroup": cgroup}
                active_other = {**active_owned, "InvocationID": "c" * 32}
                with patch.object(m, "actor_properties", side_effect=[active_owned, active_other]), \
                     patch.object(m.system, "identity", return_value=1234), \
                     patch.object(monitor.subprocess, "run") as run:
                    with self.assertRaisesRegex(ValueError, "changed before exact owned stop"):
                        m.stop_owned_actor(server_inv)
                    run.assert_not_called()
                (out / "natural_join.json").unlink()
                with self.assertRaises(FileNotFoundError):
                    m.verify_actor_launch(launch, server_inv)

    def test_terminal_success_still_requires_post_witness(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            receipts = out / "monitor_receipts"; receipts.mkdir()
            actor_inv = "b" * 32
            actor = {"ActiveState": "inactive", "InvocationID": "",
                     "ControlGroup": "", "MainPID": "0", "Result": "success"}
            group = (f"/user.slice/user-{os.getuid()}.slice/"
                     f"user@{os.getuid()}.service/app.slice/{monitor.ACTOR_UNIT}")
            (receipts / "actor_launch.json").write_text(json.dumps({
                "actor_invocation_id": actor_inv, "actor_pid": 999999991,
                "actor_start_ticks": 1234, "actor_cgroup": group}))
            (out / "actor_start.json").write_text(json.dumps({
                "actor_invocation_id": actor_inv, "actor_pid": 999999991}))
            (receipts / "actor_launch_terminal.json").write_text(json.dumps({
                "returncode": 0, "stderr": f"invocation ID: {actor_inv}"}))
            join_raw = b'{"result":{"status":"complete_neutral_density","generated_token_ids":[100]}}'
            (out / "natural_join.json").write_bytes(join_raw)
            stop = {"reason": "all_pp_post_attestation_complete"}
            with patch.object(terminal, "original_pid_gone_or_reused", return_value=True):
                with self.assertRaises(FileNotFoundError):
                    terminal.completed_capture(artifact=out, receipts=receipts,
                        stop=stop, actor=actor, cgroup_empty=lambda _: True)
                (out / "post_request_attestation.json").write_text(json.dumps({
                    "status": "all_pp_zero_adapter_join_pass",
                    "natural_join_sha256": hashlib.sha256(join_raw).hexdigest(),
                    "all_pp_post_request_unchanged": True}))
                terminal.completed_capture(artifact=out, receipts=receipts,
                    stop=stop, actor=actor, cgroup_empty=lambda _: True)
                with self.assertRaisesRegex(ValueError, "post witness"):
                    terminal.completed_capture(artifact=out, receipts=receipts,
                        stop=stop, actor={**actor, "InvocationID": "c" * 32},
                        cgroup_empty=lambda _: True)


if __name__ == "__main__":
    unittest.main()
