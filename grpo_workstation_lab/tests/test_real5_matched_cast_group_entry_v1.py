"""Focused CPU tests of the new actor namespace and fresh-group boundaries."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import real5_matched_cast_group_entry_v1 as collector
import qatservicev93_witness as witness


class MatchedCastBindingTests(unittest.TestCase):
    def test_witness_rebinds_only_original_method_globals(self):
        original = witness.frozen.ServiceWitness
        self.assertIs(witness.ServiceWitness.__init__.__code__, original.__init__.__code__)
        self.assertIs(witness.ServiceWitness.__call__.__code__, original.__call__.__code__)
        self.assertEqual(witness.ServiceWitness.__call__.__closure__, original.__call__.__closure__)
        self.assertIs(witness.ServiceWitness.__call__.__globals__['launcher'], collector.launcher)
        self.assertEqual(witness.CGROUP.rsplit('/', 1)[-1], collector.launcher.UNIT)
        parameters = dict(unit=collector.launcher.UNIT,
            config_path=collector.launcher.ARTIFACT / 'server_config.json',
            base_url='http://127.0.0.1:8023/v1', expected_gpu_uuids=list(witness.resident.UUIDS))
        actual = witness.ServiceWitness(**parameters)
        self.assertEqual(actual.unit, 'grpo-lab-qatservicev93.service')
        self.assertIsNone(actual.selected)
        for change in ({'unit': witness.frozen.launcher.UNIT},
                       {'config_path': witness.frozen.launcher.ARTIFACT / 'server_config.json'}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'exact training service'):
                witness.ServiceWitness(**{**parameters, **change})

    def test_frozen_preflight_keeps_bytecode_and_new_bindings(self):
        self.assertIs(collector._preflight.__code__, collector.frozen.preflight.__code__)
        self.assertEqual(collector._preflight.__globals__['UNIT'], collector.UNIT)
        self.assertIs(collector._preflight.__globals__['launcher'], collector.launcher)
        self.assertTrue(set(collector.frozen.SOURCE_PATHS).issubset(collector.SOURCE_PATHS))
        self.assertIs(collector.AttemptValidator, __import__('real5_complete_capture_v2').AttemptValidator)

    def test_preflight_rejects_old_group_actor_or_recovery(self):
        directory = collector.LAB / 'experiments' / collector.EXPERIMENT
        parent = directory / 'capture_parent_manifest_v1.json'
        config = collector.launcher.ARTIFACT / 'server_config.json'
        owner = json.loads((collector.launcher.ARTIFACT / 'parent_owned_v1.json').read_text())
        manifest = {'actor_arithmetic_candidate': 'QATSERVICEV93_emulate_precision_casts_true',
            'requires_entirely_fresh_group': True,
            'actor_parent_owned_path': str(collector.launcher.ARTIFACT / 'parent_owned_v1.json'),
            'actor_parent_owned_sha256': collector.controller.prior.sha256(
                collector.launcher.ARTIFACT / 'parent_owned_v1.json'),
            'original_service_owner': {key: owner['control_group' if key == 'cgroup' else key]
                for key in ('invocation_id', 'main_pid', 'main_start_ticks', 'cgroup')}}
        with patch.object(collector, '_preflight', return_value=(manifest, directory / 'group', config)):
            self.assertEqual(collector.preflight(parent)[1], directory / 'group')
        for change in ({'requires_entirely_fresh_group': False},
                       {'actor_arithmetic_candidate': 'QATSERVICEV92'},
                       {'recovered_completion_snapshot': {}},
                       {'original_service_owner': {**manifest['original_service_owner'], 'main_pid': 1}}):
            wrong = {**manifest, **change}
            with self.subTest(change=change), patch.object(collector, '_preflight',
                    return_value=(wrong, directory / 'group', config)), self.assertRaises(ValueError):
                collector.preflight(parent)
        with patch.object(collector, '_preflight', return_value=(manifest,
                collector.LAB / 'experiments/REAL5K6CAPTUREV3/group', config)), self.assertRaises(ValueError):
            collector.preflight(parent)

    def test_fresh_validator_rejects_preexisting_native_or_pp_capture(self):
        with tempfile.TemporaryDirectory() as temporary:
            artifact = Path(temporary)
            (artifact / 'capture').mkdir()
            (artifact / 'resident').mkdir()
            for relative in ('capture/terminal-old.json', 'resident/resident-request-old.json'):
                path = artifact / relative
                path.write_text('{}')
                with self.subTest(relative=relative), self.assertRaises(ValueError):
                    collector.AttemptValidator(artifact=artifact, service=lambda: None)
                path.unlink()
            validator = collector.AttemptValidator(artifact=artifact, service=lambda: None)
            self.assertIsNone(validator.baseline_path)
            self.assertFalse(validator.recovery_verified)

    def test_new_receipt_publication_is_exclusive_and_cpu_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'receipt.json'
            collector.save_new(path, {'optimizer_admission': False})
            with self.assertRaises(FileExistsError):
                collector.save_new(path, {'optimizer_admission': True})
            self.assertFalse(json.loads(path.read_text())['optimizer_admission'])
        import torch
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main(verbosity=2)
