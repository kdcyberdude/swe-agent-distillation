import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import run_one_openscience_v4 as runner  # noqa: E402


def inspected(root: Path, name="owned", marker="marker", cid="a" * 64):
    mounts = runner.expected_mounts(root)
    configured = [{"Type": "bind", "Source": str(source), "Target": target,
                   "ReadOnly": readonly} for target, (source, readonly) in mounts.items()]
    actual = [{"Type": "bind", "Source": str(source), "Destination": target,
               "RW": not readonly} for target, (source, readonly) in mounts.items()]
    return {"Image": runner.IMAGE_ID, "Name": "/" + name, "Id": cid,
            "Config": {"Image": runner.IMAGE,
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
            runner.prepare(root, {"model": runner.MODEL, "context": 65536,
                                  "max_output": 2048, "steps": 3,
                                  "server_config_path": str(server),
                                  "server_config_sha256": runner.base.sha256(server)})
            config = json.loads((root / "private/config/openscience.json").read_text())
            self.assertEqual(config["sandbox"], {"enabled": False})
            self.assertEqual(config["model"], "local/" + runner.MODEL)
            self.assertEqual(config["permission"]["webfetch"], "deny")
            self.assertEqual(config["provider"]["local"]["models"][runner.MODEL]
                             ["limit"], {"context": 65536, "output": 2048})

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
            ):
                value = inspected(root)
                mutation(value)
                with self.assertRaises(RuntimeError):
                    runner.validate_inspect(value, root, "owned", "marker")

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
            record = {"status": "running", "cleanup": {}}
            cid = "b" * 64
            with patch.object(runner, "inspect_owned", side_effect=[(cid, {"id": cid}), None]), patch.object(
                    runner.proven, "checked") as checked:
                runner.reconcile_attempt(Path(directory), record, "owned", "marker",
                                         launch_confirmed=True)
            checked.assert_called_once_with(["docker", "rm", "-f", cid], timeout=20)
            self.assertTrue(record["cleanup"]["actor_removed"])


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


if __name__ == "__main__":
    unittest.main()
