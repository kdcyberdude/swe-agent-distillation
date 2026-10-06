"""Explicit immutable recovery input checks; no model, GPU or actor execution."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB_SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_SOURCE / 'adapters'))
import genuine_episode_world3_replay_v2 as replay

spec = importlib.util.spec_from_file_location('old_parser_tests',
    LAB_SOURCE / 'tests/test_genuine_episode_world3_replay_v1.py')
old_tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_tests)


class RecoveryInputTests(unittest.TestCase):
    def fixture(self, root):
        lab, old_spec, parent, pins, joined, _ = old_tests.ParserTests().fixture(root)
        reports = lab / 'reports'
        reports.mkdir()
        directory = Path(old_spec['run_dir'])
        receipt = copy.deepcopy(old_spec['completed_receipt'])
        failed = copy.deepcopy(receipt)
        failed.update(status='invalid', error='HTTP/native terminal reason mismatch')
        ledger_path = directory.parent / 'group_real5_v1.json'
        ledger = json.loads(ledger_path.read_text())
        ledger['attempts'] = [failed]
        ledger['status'] = 'incomplete'
        ledger_path.write_text(json.dumps(ledger))
        pins[str(ledger_path.relative_to(root))] = replay.digest(ledger_path)

        def save(name, row):
            path = reports / name
            path.write_text(json.dumps(row))
            pins[str(path.relative_to(root))] = replay.digest(path)
            return {'path': str(path), 'sha256': replay.digest(path)}

        parent['original_service_owner'] = {'identity': 'same'}
        parent_link = save('original_parent.json', parent)
        baseline = {'kind': 'real5_capture_recovery_immutable_baseline_v1',
            'root_authorized_recovery': True, 'source_sha256': dict(pins)}
        baseline_link = save('baseline.json', baseline)
        joined = copy.deepcopy(joined)
        joined.update(schema_version=2, kind='real5_complete_capture_join_v2')
        # Preserve the genuinely different native/HTTP terminal reasons.
        joined['joins'][0]['result'].update(finish_reason='length', http_finish_reason='tool_calls')
        join_link = save('new_complete_capture_join_v2.json', joined)
        receipt.update(complete_capture_join_path=join_link['path'],
            complete_capture_join_sha256=join_link['sha256'])
        validated_link = save('validation_receipt.json', receipt)
        validator_link = save('validator_source_fixture.json', {'CPU_fixture': True})
        snapshot = {'schema_version': 1, 'kind': 'real5_completed_episode_recovery_snapshot_v1',
            'status': 'complete', 'root_authorized_recovery': True, 'synthetic': False,
            'read_only_no_actor_rerun': True, 'optimizer_admission': False,
            'numerical_actor_qualification': False, 'genuine_K6_group_qualified': False,
            'original_capture_parent_manifest': parent_link, 'immutable_baseline': baseline_link,
            'original_group_ledger': {'path': str(ledger_path), 'sha256': replay.digest(ledger_path)},
            'original_failed_attempt': failed, 'completed_receipt': receipt,
            'validation_receipt': validated_link,
            'recovery_validator_source_sha256': {str(Path(validator_link['path']).relative_to(root)): validator_link['sha256']},
            'result': {'path': str(directory / 'result.json'), 'sha256': replay.digest(directory / 'result.json')},
            'complete_capture_join': join_link}
        snapshot_link = save('root_completion_snapshot.json', snapshot)
        spec = {'run_dir': str(directory), 'recovery_snapshot': snapshot_link}
        return lab, spec, parent, pins, snapshot, save, ledger_path

    def patches(self, root, lab):
        return (patch.object(replay, 'ROOT', root), patch.object(replay, 'LAB', lab),
                patch.object(replay.previous, 'ROOT', root), patch.object(replay.previous, 'LAB', lab))

    def test_recovered_completion_preserves_failed_ledger_and_native_reason(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lab, spec, parent, pins, snapshot, save, ledger_path = self.fixture(root)
            original = ledger_path.read_bytes()
            a, b, c, d = self.patches(root, lab)
            with a, b, c, d:
                episode = replay.complete_episode(spec, parent, pins)
            self.assertEqual(ledger_path.read_bytes(), original)
            self.assertTrue(episode['original_failed_attempt_preserved'])
            self.assertEqual(episode['completion_origin'], 'root_read_only_capture_recovery')
            self.assertEqual(episode['segments'][0]['native_finish_reason'], 'length')
            self.assertEqual(episode['segments'][0]['http_finish_reason'], 'tool_calls')

    def test_root_authority_baseline_and_validation_receipt_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lab, spec, parent, pins, snapshot, save, ledger_path = self.fixture(root)
            a, b, c, d = self.patches(root, lab)
            with a, b, c, d:
                for key, value in [('root_authorized_recovery', False), ('synthetic', True),
                                   ('read_only_no_actor_rerun', False), ('optimizer_admission', True)]:
                    altered = {**snapshot, key: value}
                    broken = {**spec, 'recovery_snapshot': save('root_completion_snapshot.json', altered)}
                    with self.assertRaisesRegex(ValueError, 'explicit root'):
                        replay.complete_episode(broken, parent, pins)
                altered = copy.deepcopy(snapshot)
                altered['completed_receipt']['calls'] = 1
                broken = {**spec, 'recovery_snapshot': save('root_completion_snapshot.json', altered)}
                with self.assertRaisesRegex(ValueError, 'validation receipt'):
                    replay.complete_episode(broken, parent, pins)

    def test_changed_historical_execution_or_missing_baseline_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lab, spec, parent, pins, snapshot, save, ledger_path = self.fixture(root)
            a, b, c, d = self.patches(root, lab)
            with a, b, c, d:
                altered = copy.deepcopy(snapshot)
                altered['completed_receipt']['service_after'] = {'identity': 'different'}
                broken = {**spec, 'recovery_snapshot': save('root_completion_snapshot.json', altered)}
                with self.assertRaisesRegex(ValueError, 'original execution'):
                    replay.complete_episode(broken, parent, pins)
                altered = copy.deepcopy(snapshot)
                baseline = json.loads(Path(snapshot['immutable_baseline']['path']).read_text())
                baseline['source_sha256'].pop(str(ledger_path.relative_to(root)))
                altered['immutable_baseline'] = save('baseline_missing.json', baseline)
                broken = {**spec, 'recovery_snapshot': save('root_completion_snapshot.json', altered)}
                with self.assertRaisesRegex(ValueError, 'outside original immutable baseline'):
                    replay.complete_episode(broken, parent, pins)

    def test_gpu_run_and_scoring_bytecode_are_unchanged(self):
        self.assertIs(replay.run.__code__, replay.previous.run.__code__)
        self.assertIs(replay.segment_case, replay.previous.segment_case)
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
