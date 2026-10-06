from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'openscience_workstation_lab/orchestration'))
from queue_actor_ids_v2 import actor_ids


class ActorIDTests(unittest.TestCase):
    def fixture(self, path):
        command = ['python', 'runner.py', '--output-dir', str(path / 'episode')]
        manifest = {'runner_argv': command, 'resource_request': {'artifact_root': str(path)}}
        receipt = {'owned_container_ids': [], 'runner_argv': command}
        log = f'docker run --mount type=bind,src={path}/episode/workspace,dst=/workspace --mount type=bind,src=/sandbox/setup.py,dst=/sandbox/setup.py,readonly gemma-swe-sandbox:public sleep 365d\nStarted container minisweagent-abc123 with ID \n' + 'a' * 64 + '\n'
        (path / 'runner.log').write_text(log)
        return manifest, receipt, log

    def test_automatic_removal_recovers_original_id_without_changing_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, receipt, _ = self.fixture(Path(directory))
            ids, proof = actor_ids(manifest, receipt)
            self.assertEqual(ids, ['a' * 64])
            self.assertEqual(proof['method'], 'original_runner_log_after_automatic_removal')
            self.assertEqual(receipt['owned_container_ids'], [])

    def test_missing_or_ambiguous_or_foreign_runner_evidence_is_rejected(self):
        for fault in ('missing', 'ambiguous', 'foreign_workspace', 'foreign_command', 'foreign_image', 'workspace_prefix_collision', 'image_prefix_collision', 'destination_prefix_collision', 'wrong_image_command'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                manifest, receipt, log = self.fixture(path)
                if fault == 'missing': log = log.split('Started container')[0]
                if fault == 'ambiguous': log += 'Started container minisweagent-other with ID ' + 'b' * 64
                if fault == 'foreign_workspace': log = log.replace(str(path / 'episode/workspace'), '/foreign')
                if fault == 'foreign_command': receipt['runner_argv'] = ['foreign']
                if fault == 'foreign_image': log = log.replace('gemma-swe-sandbox:public', 'foreign:latest')
                if fault == 'workspace_prefix_collision': log = log.replace(str(path / 'episode/workspace'), str(path / 'episode/workspace-foreign'))
                if fault == 'image_prefix_collision': log = log.replace('gemma-swe-sandbox:public', 'gemma-swe-sandbox:publicevil')
                if fault == 'destination_prefix_collision': log = log.replace('dst=/workspace ', 'dst=/workspace-foreign ')
                if fault == 'wrong_image_command': log = log.replace('sleep 365d', 'foreign command')
                (path / 'runner.log').write_text(log)
                with self.assertRaises(RuntimeError): actor_ids(manifest, receipt)

    def test_recorded_cleanup_ids_remain_authoritative(self):
        ids, proof = actor_ids({}, {'owned_container_ids': ['b' * 64]})
        self.assertEqual(ids, ['b' * 64])
        self.assertEqual(proof['method'], 'original_cleanup_receipt')


if __name__ == '__main__': unittest.main()
