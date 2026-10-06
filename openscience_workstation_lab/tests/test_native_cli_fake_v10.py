import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "tests"))
import native_cli_fake_v10 as probe  # noqa: E402


def valid_inspect(root, name="owned", marker="marker", cid="a" * 64):
    expected = {
        "/workspace": (root / "workspace", False),
        "/agent_home": (root / "private", False),
        "/bridge_socket": (root / "private/relay", True),
        "/bridge/relay.py": (probe.RELAY_PATH, True),
        "/opt/openscience/openscience": (probe.RUNTIME, True),
    }
    configured = [{"Type": "bind", "Source": str(source), "Target": target,
                   "ReadOnly": readonly} for target, (source, readonly) in expected.items()]
    actual = [{"Type": "bind", "Source": str(source), "Destination": target,
               "RW": not readonly} for target, (source, readonly) in expected.items()]
    return {"Image": probe.IMAGE_ID, "Name": "/" + name, "Id": cid,
            "Config": {"Image": probe.IMAGE,
                       "Labels": {probe.MARKER_LABEL: marker},
                       "Env": [f"{key}={value}" for key, value in probe.base.isolated_env().items()]},
            "HostConfig": {"NetworkMode": "none", "Privileged": False,
                           "CapAdd": None, "CapDrop": ["ALL"],
                           "SecurityOpt": ["no-new-privileges"],
                           "NanoCpus": 2_000_000_000, "Memory": 8 * 1024**3,
                           "MemorySwap": 8 * 1024**3, "PidsLimit": 128,
                           "PidMode": "", "IpcMode": "private", "Binds": None,
                           "Devices": [], "DeviceRequests": None, "Mounts": configured},
            "Mounts": actual}


class V10InspectTests(unittest.TestCase):
    def test_fake_model_declares_requested_context_and_output_envelope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "episode"
            probe.prepare(root)
            config = json.loads((root / "private/config/openscience.json").read_text())
            limits = config["provider"]["local"]["models"][probe.MODEL]["limit"]
            self.assertEqual(limits, {"context": 65536, "output": 32768})
            self.assertEqual(config["sandbox"], {"enabled": False})
            self.assertEqual(probe.base.isolated_env()["OPENSCIENCE_CONFIG_DIR"],
                             "/agent_home/config")
            self.assertEqual(probe.base.isolated_env()["OPENSCIENCE_DISABLE_PROJECT_CONFIG"], "1")

    def test_v9_failed_bash_event_does_not_count_as_completed(self):
        prior = LAB / "experiments/OPENSCIENCENATIVEFAKEV9/events.jsonl"
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            probe.require_completed_bash(prior)

    def test_only_one_completed_bash_event_qualifies(self):
        event = {"type": "tool_use", "part": {"tool": "bash",
                 "state": {"status": "completed", "output": "42"}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text(json.dumps(event) + "\n")
            self.assertEqual(probe.require_completed_bash(path), event)
            path.write_text((json.dumps(event) + "\n") * 2)
            with self.assertRaisesRegex(RuntimeError, "did not complete"):
                probe.require_completed_bash(path)

    def test_docker_omits_false_readonly_only_for_writable_configured_mounts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            observed = valid_inspect(root)
            for mount in observed["HostConfig"]["Mounts"]:
                if mount["Target"] in ("/workspace", "/agent_home"):
                    del mount["ReadOnly"]
            self.assertEqual(len(probe.validate_inspect(observed, root)["mounts"]), 5)
            wrong = copy.deepcopy(observed)
            wrong["HostConfig"]["Mounts"][0]["ReadOnly"] = True
            with self.assertRaisesRegex(RuntimeError, "write mode"):
                probe.validate_inspect(wrong, root)
            wrong = copy.deepcopy(observed)
            del wrong["HostConfig"]["Mounts"][2]["ReadOnly"]
            with self.assertRaisesRegex(RuntimeError, "write mode"):
                probe.validate_inspect(wrong, root)
            wrong = copy.deepcopy(observed)
            wrong["Mounts"][0]["RW"] = False
            with self.assertRaisesRegex(RuntimeError, "write mode"):
                probe.validate_inspect(wrong, root)

    def test_long_actual_socket_path_binds_via_short_alias_and_is_unlinked(self):
        proposed_socket = LAB / "experiments/OPENSCIENCENATIVEFAKEV10/private/relay/model.sock"
        self.assertGreater(len(os.fsencode(proposed_socket)), 107)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / ("long" * 25) / "episode"
            actual_socket = root / "private/relay/model.sock"
            self.assertGreater(len(os.fsencode(actual_socket)), 107)
            bound_paths = []
            original_serve_host = probe.relay.serve_host

            def serve_host(alias, url):
                bound_paths.append(str(alias))
                host = original_serve_host(alias, url)
                self.assertTrue(actual_socket.is_socket())
                return host

            def checked(argv, **_kwargs):
                if argv[:2] == ["docker", "run"]:
                    self.assertTrue(actual_socket.is_socket())
                    raise subprocess.TimeoutExpired(argv, 25)
                self.fail("No Docker removal is allowed without owned inspection")

            def docker_run(argv, **_kwargs):
                return subprocess.CompletedProcess(argv, 1, "", "No such object")

            with patch.object(probe, "source_gate"), patch.object(
                    probe, "snapshot_sources", return_value={}), patch.object(
                    probe, "checked", side_effect=checked), patch.object(
                    probe.relay, "serve_host", side_effect=serve_host), patch.object(
                    probe.subprocess, "run", side_effect=docker_run):
                with self.assertRaises(SystemExit):
                    probe.run(root)
            self.assertEqual(len(bound_paths), 1)
            self.assertRegex(bound_paths[0], r"^/proc/self/fd/[0-9]+/model\.sock$")
            self.assertLess(len(os.fsencode(bound_paths[0])), 108)
            directory_fd = int(Path(bound_paths[0]).parent.name)
            with self.assertRaises(OSError):
                os.fstat(directory_fd)
            self.assertFalse(actual_socket.exists())
            receipt = json.loads((root / "receipt.json").read_text())
            self.assertTrue(receipt["cleanup"]["host_socket_unlinked"])
            self.assertTrue(receipt["cleanup"]["socket_dir_fd_closed"])
            self.assertIn("unresolved_container", receipt)

    def test_valid_and_spoofed_inspects(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = valid_inspect(root)
            receipt = probe.validate_inspect(valid, root)
            self.assertEqual(receipt["network"], "none")
            self.assertEqual(len(receipt["mounts"]), 5)
            faults = (
                lambda value: value["HostConfig"]["Mounts"][0].update(Source="/home/kd/.aws"),
                lambda value: value["Mounts"][0].update(Source="/home/kd/.aws"),
                lambda value: value["HostConfig"]["Mounts"][2].update(ReadOnly=False),
                lambda value: value["Mounts"][2].update(RW=True),
                lambda value: value["HostConfig"].update(CapDrop=[]),
                lambda value: value["HostConfig"].update(Memory=0),
                lambda value: value["HostConfig"].update(MemorySwap=0),
                lambda value: value["HostConfig"].update(NanoCpus=0),
                lambda value: value["HostConfig"].update(PidsLimit=0),
                lambda value: value["HostConfig"].update(NetworkMode="host"),
                lambda value: value["HostConfig"].update(Privileged=True),
                lambda value: value["HostConfig"].update(DeviceRequests=[{}]),
                lambda value: value["Config"].update(Image="other-image"),
                lambda value: value["Config"]["Env"].append("OPENAI_API_KEY=secret"),
                lambda value: value["Config"]["Env"].remove("OPENSCIENCE_DISABLE_PROJECT_CONFIG=1"),
            )
            for fault in faults:
                modified = copy.deepcopy(valid)
                fault(modified)
                with self.subTest(fault=fault), self.assertRaises(RuntimeError):
                    probe.validate_inspect(modified, root)

    def test_source_snapshot_closes_imported_lab_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "new"
            probe.prepare(root)
            proposal = Path(directory) / "proposal.json"
            proposal.write_text("{}")
            with patch.object(probe, "PROPOSAL_PATH", proposal):
                receipt = probe.snapshot_sources(root)
            self.assertEqual(len(receipt), 4)
            for path, entry in receipt.items():
                if "snapshot" in entry:
                    self.assertEqual(entry["sha256"], probe.sha256(Path(entry["snapshot"])))
            self.assertIn(str(proposal), receipt)

    def test_direct_path_without_execute_is_inert(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "episode"
            result = subprocess.run([sys.executable, str(Path(probe.__file__)),
                                     "--output-dir", str(out)],
                                    text=True, capture_output=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("no Docker action taken", result.stderr)
            self.assertFalse(out.exists())

    def test_ambiguous_launch_outcomes_reconcile_exact_owned_id(self):
        with tempfile.TemporaryDirectory() as directory:
            for outcome in ("timeout", "nonzero", "malformed"):
                with self.subTest(outcome=outcome):
                    root = Path(directory) / outcome
                    cid = "a" * 64
                    calls = []

                    def checked(argv, **_kwargs):
                        calls.append(argv)
                        if argv[:2] == ["docker", "run"]:
                            attempt = json.loads((root / "container_attempt.json").read_text())
                            self.assertEqual(attempt["status"], "launching")
                            self.assertIn("invocation_marker", json.loads(
                                (root / "receipt.json").read_text()))
                            if outcome == "timeout":
                                raise subprocess.TimeoutExpired(argv, 25)
                            if outcome == "nonzero":
                                raise RuntimeError("daemon returned nonzero after create")
                            return "malformed-id"
                        return ""

                    def docker_run(argv, **_kwargs):
                        self.assertEqual(argv[:2], ["docker", "inspect"])
                        attempt = json.loads((root / "container_attempt.json").read_text())
                        fake = valid_inspect(root, attempt["name"], attempt["marker"], cid)
                        return subprocess.CompletedProcess(argv, 0, json.dumps([fake]), "")

                    with patch.object(probe, "source_gate"), patch.object(
                            probe, "snapshot_sources", return_value={}), patch.object(
                            probe, "checked", side_effect=checked), patch.object(
                            probe.subprocess, "run", side_effect=docker_run):
                        with self.assertRaises(SystemExit):
                            probe.run(root)
                    receipt = json.loads((root / "receipt.json").read_text())
                    self.assertEqual(receipt["status"], "fail")
                    self.assertTrue(receipt["cleanup"]["container_removed"])
                    self.assertNotIn("unresolved_container", receipt)
                    self.assertIn(["docker", "rm", "-f", cid], calls)
                    self.assertFalse(any(argv[:2] == ["docker", "exec"] for argv in calls))

    def test_unproved_name_is_durable_unresolved_and_never_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "episode"
            calls = []

            def checked(argv, **_kwargs):
                calls.append(argv)
                if argv[:2] == ["docker", "run"]:
                    raise subprocess.TimeoutExpired(argv, 25)
                return ""

            def docker_run(argv, **_kwargs):
                attempt = json.loads((root / "container_attempt.json").read_text())
                fake = valid_inspect(root, attempt["name"], "wrong-marker")
                return subprocess.CompletedProcess(argv, 0, json.dumps([fake]), "")

            with patch.object(probe, "source_gate"), patch.object(
                    probe, "snapshot_sources", return_value={}), patch.object(
                    probe, "checked", side_effect=checked), patch.object(
                    probe.subprocess, "run", side_effect=docker_run):
                with self.assertRaises(SystemExit):
                    probe.run(root)
            receipt = json.loads((root / "receipt.json").read_text())
            self.assertEqual(receipt["status"], "fail")
            self.assertIn("unresolved_container", receipt)
            self.assertIn("invocation marker differs", receipt["unresolved_container"]["reason"])
            self.assertFalse(any(argv[:3] == ["docker", "rm", "-f"] for argv in calls))

    def test_absent_after_ambiguous_launch_remains_unresolved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "episode"

            def checked(argv, **_kwargs):
                if argv[:2] == ["docker", "run"]:
                    raise subprocess.TimeoutExpired(argv, 25)
                self.fail("No Docker removal is allowed without owned inspection")

            def docker_run(argv, **_kwargs):
                return subprocess.CompletedProcess(argv, 1, "", "No such object")

            with patch.object(probe, "source_gate"), patch.object(
                    probe, "snapshot_sources", return_value={}), patch.object(
                    probe, "checked", side_effect=checked), patch.object(
                    probe.subprocess, "run", side_effect=docker_run):
                with self.assertRaises(SystemExit):
                    probe.run(root)
            receipt = json.loads((root / "receipt.json").read_text())
            self.assertTrue(receipt["cleanup"]["named_container_absent"])
            self.assertIn("unresolved_container", receipt)
            self.assertEqual(receipt["unresolved_container"]["name"],
                             receipt["attempted_container_name"])


if __name__ == "__main__":
    unittest.main()
