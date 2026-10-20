"""Admission and cleanup regressions for the device-free compiler worker."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import inference_adk_qat_global_small_compile as worker


class Admission(unittest.TestCase):
    def invoke(self, root, work, outcome=0, sources=None, calls=None):
        plan = root / 'plan.json'
        plan.write_text(json.dumps(dict(work=str(work), candidate=str(root), source_sha256=sources or {})))
        calls = [] if calls is None else calls

        def execute(command, **kwargs):
            calls.append(command)
            if command[1] == 'run':
                if outcome == 'timeout':
                    raise subprocess.TimeoutExpired(command, kwargs['timeout'])
                return subprocess.CompletedProcess(command, outcome)
            return subprocess.CompletedProcess(command, 0)

        with patch.object(worker.subprocess, 'run', side_effect=execute):
            worker.run(plan, root / 'output')
        return calls

    def test_outside_artifact_disk_rejected_before_docker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            calls = []
            with self.assertRaises(AssertionError):
                self.invoke(root, root / 'work', calls=calls)
            self.assertEqual(calls, [])

    def test_changed_source_rejected_before_docker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'source.py'
            source.write_text('changed')
            calls = []
            with self.assertRaises(AssertionError):
                self.invoke(root, root / 'work', sources={str(source): '0' * 64}, calls=calls)
            self.assertEqual(calls, [])

    def test_hidden_gpu_and_scoped_cleanup_on_success(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(worker.Path, 'is_relative_to', return_value=True):
            root = Path(temp)
            calls = self.invoke(root, root / 'work')
            command, cleanup = calls
            self.assertIn('--runtime=runc', command)
            self.assertIn('CUDA_VISIBLE_DEVICES=', command)
            self.assertIn('NVIDIA_VISIBLE_DEVICES=void', command)
            self.assertNotIn('--gpus', command)
            self.assertIn('--read-only', command)
            self.assertIn('--network=none', command)
            self.assertEqual(cleanup, ['docker', 'rm', '-f', command[command.index('--name') + 1]])

    def test_timeout_preserves_log_and_cleans_only_owned_container(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(worker.Path, 'is_relative_to', return_value=True):
            root = Path(temp)
            calls = []
            with self.assertRaises(subprocess.TimeoutExpired):
                self.invoke(root, root / 'work', outcome='timeout', calls=calls)
            launch = json.loads((root / 'output/launch.json').read_text())['command']
            self.assertTrue(launch[launch.index('--name') + 1].startswith('e2b-qat-small-cpu-'))
            self.assertEqual(calls[-1], ['docker', 'rm', '-f', launch[launch.index('--name') + 1]])
            self.assertTrue((root / 'output/compile.log').exists())


if __name__ == '__main__':
    unittest.main()
