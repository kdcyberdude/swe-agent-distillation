"""CPU fake Docker tests; no daemon contact."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from real5_cleanup_v1 import AttemptDockerCleanup


class FakeDocker:
    def __init__(self, run_dir):
        self.owned = "a" * 64
        self.unrelated = "b" * 64
        self.items = {
            self.owned: {"Id": self.owned, "Name": "/agent-123-fastapi_14301",
                         "Mounts": [{"Type": "bind", "Source": str(run_dir / "workspace"),
                                     "Destination": "/workspace"}]},
            self.unrelated: {"Id": self.unrelated, "Name": "/unrelated",
                             "Mounts": [{"Type": "bind", "Source": "/other/workspace",
                                         "Destination": "/workspace"}]},
        }
        self.actions = []
        self.auto_remove_on_stop = False

    def __call__(self, argv):
        if argv[:3] == ["docker", "ps", "-aq"]:
            return "\n".join(self.items) + "\n"
        if argv[:2] == ["docker", "inspect"]:
            return json.dumps([self.items[cid] for cid in argv[2:]])
        if argv[:2] == ["docker", "stop"]:
            self.actions.append(argv)
            if self.auto_remove_on_stop:
                del self.items[argv[-1]]
            return argv[-1]
        if argv[:2] == ["docker", "rm"]:
            self.actions.append(argv)
            del self.items[argv[-1]]
            return argv[-1]
        raise AssertionError(argv)


class CleanupTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run_dir = Path(self.temp.name) / "group" / "attempt_00_seed_2026092900"
        self.run_dir.mkdir(parents=True)
        self.docker = FakeDocker(self.run_dir)
        self.cleanup = AttemptDockerCleanup(self.docker)

    def test_scoped_cleanup_and_repeat_are_idempotent(self):
        self.docker.items[self.docker.owned]["Name"] = "/mini-swe-generated-name"
        self.docker.items[self.docker.unrelated]["Mounts"].append(
            {"Type": "tmpfs", "Source": "", "Destination": "/tmp"})
        first = self.cleanup(self.run_dir)
        self.assertEqual(first["removed"], [self.docker.owned])
        self.assertIn(self.docker.unrelated, self.docker.items)
        self.assertEqual([x[:2] for x in self.docker.actions],
                         [["docker", "stop"], ["docker", "rm"]])
        second = self.cleanup(self.run_dir)
        self.assertEqual(second["removed"], [])
        self.assertEqual(len(self.docker.actions), 2)

    def test_ambiguous_task_mount_fails_without_mutation(self):
        self.docker.items[self.docker.owned]["Mounts"][0]["Source"] = str(self.run_dir / "other")
        with self.assertRaisesRegex(ValueError, "ambiguous attempt mount"):
            self.cleanup(self.run_dir)
        self.assertEqual(self.docker.actions, [])

    def test_stop_auto_removes_runner_container_and_repeat_is_empty(self):
        self.docker.auto_remove_on_stop = True
        first = self.cleanup(self.run_dir)
        self.assertEqual(first["auto_removed"], [self.docker.owned])
        self.assertEqual(first["removed"], [])
        self.assertEqual([x[:2] for x in self.docker.actions], [["docker", "stop"]])
        self.assertIn(self.docker.unrelated, self.docker.items)
        second = self.cleanup(self.run_dir)
        self.assertEqual(second["owned_before"], [])
        self.assertEqual(len(self.docker.actions), 1)

    def test_auto_removal_before_stop_is_confirmed_without_mutation(self):
        calls = 0
        def changing(argv):
            nonlocal calls
            if argv[:3] == ["docker", "ps", "-aq"]:
                calls += 1
                if calls == 2:
                    del self.docker.items[self.docker.owned]
            return self.docker(argv)
        receipt = AttemptDockerCleanup(changing)(self.run_dir)
        self.assertEqual(receipt["vanished_before_stop"], [self.docker.owned])
        self.assertEqual(self.docker.actions, [])
        self.assertIn(self.docker.unrelated, self.docker.items)

    def test_auto_removal_during_stop_error_is_confirmed(self):
        def vanishing(argv):
            if argv[:2] == ["docker", "stop"]:
                del self.docker.items[self.docker.owned]
                raise subprocess.CalledProcessError(1, argv, "No such container")
            return self.docker(argv)
        receipt = AttemptDockerCleanup(vanishing)(self.run_dir)
        self.assertEqual(receipt["vanished_during_stop"], [self.docker.owned])
        self.assertEqual(self.docker.actions, [])
        self.assertIn(self.docker.unrelated, self.docker.items)

    def test_stop_error_with_owned_id_still_present_fails(self):
        def failing(argv):
            if argv[:2] == ["docker", "stop"]:
                raise subprocess.CalledProcessError(1, argv, "daemon error")
            return self.docker(argv)
        with self.assertRaises(subprocess.CalledProcessError):
            AttemptDockerCleanup(failing)(self.run_dir)
        self.assertIn(self.docker.owned, self.docker.items)
        self.assertEqual(self.docker.actions, [])

    def test_auto_removal_during_rm_error_is_confirmed(self):
        def vanishing(argv):
            if argv[:2] == ["docker", "rm"]:
                del self.docker.items[self.docker.owned]
                raise subprocess.CalledProcessError(1, argv, "No such container")
            return self.docker(argv)
        receipt = AttemptDockerCleanup(vanishing)(self.run_dir)
        self.assertEqual(receipt["vanished_during_rm"], [self.docker.owned])
        self.assertEqual([x[:2] for x in self.docker.actions], [["docker", "stop"]])
        self.assertIn(self.docker.unrelated, self.docker.items)

    def test_list_inspect_auto_removal_race_is_confirmed(self):
        calls = 0
        def vanishing(argv):
            nonlocal calls
            if argv[:2] == ["docker", "inspect"]:
                calls += 1
                if calls == 2:
                    del self.docker.items[self.docker.owned]
                    raise subprocess.CalledProcessError(1, argv, "No such container")
            return self.docker(argv)
        receipt = AttemptDockerCleanup(vanishing)(self.run_dir)
        self.assertEqual(receipt["vanished_before_stop"], [self.docker.owned])
        self.assertEqual(self.docker.actions, [])

    def test_initial_list_inspect_auto_removal_retries_once(self):
        calls = 0
        def vanishing(argv):
            nonlocal calls
            if argv[:2] == ["docker", "inspect"]:
                calls += 1
                if calls == 1:
                    del self.docker.items[self.docker.owned]
                    raise subprocess.CalledProcessError(1, argv, "No such container")
            return self.docker(argv)
        receipt = AttemptDockerCleanup(vanishing)(self.run_dir)
        self.assertEqual(calls, 3)  # initial failure, one retry, final reconciliation
        self.assertEqual(receipt["owned_before"], [])
        self.assertEqual(receipt["owned_after"], [])
        self.assertEqual(self.docker.actions, [])
        self.assertIn(self.docker.unrelated, self.docker.items)

    def test_final_list_inspect_race_after_removal_retries_once(self):
        stale = False
        def racing(argv):
            nonlocal stale
            if argv[:2] == ["docker", "rm"]:
                result = self.docker(argv)
                stale = True
                return result
            if argv[:3] == ["docker", "ps", "-aq"] and stale:
                stale = False
                return self.docker.owned + "\n" + self.docker.unrelated + "\n"
            if argv[:2] == ["docker", "inspect"] and self.docker.owned in argv[2:]:
                if self.docker.owned not in self.docker.items:
                    raise subprocess.CalledProcessError(1, argv, "No such container")
            return self.docker(argv)
        receipt = AttemptDockerCleanup(racing)(self.run_dir)
        self.assertEqual(receipt["removed"], [self.docker.owned])
        self.assertEqual(receipt["owned_after"], [])
        self.assertIn(self.docker.unrelated, self.docker.items)

    def test_changed_ownership_fails_closed(self):
        calls = 0
        def changed(argv):
            nonlocal calls
            if argv[:3] == ["docker", "ps", "-aq"]:
                calls += 1
                if calls == 2:
                    self.docker.items[self.docker.owned]["Mounts"][0]["Source"] = "/other/workspace"
            return self.docker(argv)
        with self.assertRaisesRegex(ValueError, "identity changed"):
            AttemptDockerCleanup(changed)(self.run_dir)
        self.assertEqual(self.docker.actions, [])

    def test_new_attempt_container_fails_closed(self):
        calls = 0
        new_id = "c" * 64
        def appearing(argv):
            nonlocal calls
            if argv[:3] == ["docker", "ps", "-aq"]:
                calls += 1
                if calls == 2:
                    self.docker.items[new_id] = {
                        "Id": new_id, "Name": "/verify-456-fastapi_14301",
                        "Mounts": [{"Type": "bind", "Source": str(self.run_dir / "verification" / "workspace"),
                                    "Destination": "/workspace"}]}
            return self.docker(argv)
        with self.assertRaisesRegex(ValueError, "new attempt container"):
            AttemptDockerCleanup(appearing)(self.run_dir)
        self.assertEqual(self.docker.actions, [])

    def test_retry_after_removal_command_failure_reconciles_same_owned_id(self):
        failed = False
        def interrupting(argv):
            nonlocal failed
            if argv[:2] == ["docker", "rm"] and not failed:
                failed = True
                raise RuntimeError("interrupted before removal")
            return self.docker(argv)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            AttemptDockerCleanup(interrupting)(self.run_dir)
        self.assertIn(self.docker.owned, self.docker.items)
        receipt = self.cleanup(self.run_dir)
        self.assertEqual(receipt["owned_after"], [])
        self.assertIn(self.docker.unrelated, self.docker.items)

    def test_invalid_attempt_scope_fails_without_docker_call(self):
        with self.assertRaisesRegex(ValueError, "exact attempt"):
            self.cleanup(self.run_dir.parent)
        self.assertEqual(self.docker.actions, [])


if __name__ == "__main__":
    unittest.main()
