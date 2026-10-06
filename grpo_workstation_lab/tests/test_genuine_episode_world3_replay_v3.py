"""Baseline backlink regression checks; no model or CUDA execution."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB_SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_SOURCE / 'adapters'))
import genuine_episode_world3_replay_v3 as replay

spec = importlib.util.spec_from_file_location('recovery_parser_tests',
    LAB_SOURCE / 'tests/test_genuine_episode_world3_replay_v2.py')
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)


class BaselineBacklinkTests(unittest.TestCase):
    def fixture(self, root, altered=None):
        lab, spec, parent, pins, snapshot, save, ledger = helpers.RecoveryInputTests().fixture(root)
        join = json.loads(Path(snapshot['complete_capture_join']['path']).read_text())
        join['immutable_recovery_baseline'] = altered or snapshot['immutable_baseline']
        snapshot['complete_capture_join'] = save('new_complete_capture_join_v2.json', join)
        receipt = snapshot['completed_receipt']
        receipt.update(complete_capture_join_sha256=snapshot['complete_capture_join']['sha256'])
        snapshot['validation_receipt'] = save('validation_receipt.json', receipt)
        spec['recovery_snapshot'] = save('root_completion_snapshot.json', snapshot)
        return lab, spec, parent, pins, snapshot, save, ledger

    def test_verified_baseline_backlink_does_not_need_self_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lab, spec, parent, pins, snapshot, save, ledger = self.fixture(root)
            baseline = json.loads(Path(snapshot['immutable_baseline']['path']).read_text())
            self.assertNotIn(str(Path(snapshot['immutable_baseline']['path']).relative_to(root)), baseline['source_sha256'])
            old = ledger.read_bytes()
            with patch.object(replay.previous, 'ROOT', root), patch.object(replay.previous, 'LAB', lab), \
                    patch.object(replay.previous.previous, 'ROOT', root), patch.object(replay.previous.previous, 'LAB', lab):
                episode = replay.complete_episode(spec, parent, pins)
            self.assertEqual(episode['segments'][0]['native_finish_reason'], 'length')
            self.assertEqual(ledger.read_bytes(), old)

    def test_unmatched_baseline_backlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lab, spec, parent, pins, snapshot, save, ledger = self.fixture(root,
                {'path': '/unknown', 'sha256': '0' * 64})
            with patch.object(replay.previous, 'ROOT', root), patch.object(replay.previous, 'LAB', lab), \
                    patch.object(replay.previous.previous, 'ROOT', root), patch.object(replay.previous.previous, 'LAB', lab):
                with self.assertRaisesRegex(ValueError, 'backlink differs'):
                    replay.complete_episode(spec, parent, pins)

    def test_other_new_links_still_need_old_baseline_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lab, spec, parent, pins, snapshot, save, ledger = self.fixture(root)
            join = json.loads(Path(snapshot['complete_capture_join']['path']).read_text())
            join['unrelated_new_link'] = save('not_original.json', {'unrelated': True})
            snapshot['complete_capture_join'] = save('new_complete_capture_join_v2.json', join)
            snapshot['completed_receipt']['complete_capture_join_sha256'] = snapshot['complete_capture_join']['sha256']
            snapshot['validation_receipt'] = save('validation_receipt.json', snapshot['completed_receipt'])
            spec['recovery_snapshot'] = save('root_completion_snapshot.json', snapshot)
            with patch.object(replay.previous, 'ROOT', root), patch.object(replay.previous, 'LAB', lab), \
                    patch.object(replay.previous.previous, 'ROOT', root), patch.object(replay.previous.previous, 'LAB', lab):
                with self.assertRaisesRegex(ValueError, 'outside original immutable baseline'):
                    replay.complete_episode(spec, parent, pins)

    def test_GPU_run_bytecode_is_unchanged(self):
        self.assertIs(replay.run.__code__, replay.previous.previous.run.__code__)
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
