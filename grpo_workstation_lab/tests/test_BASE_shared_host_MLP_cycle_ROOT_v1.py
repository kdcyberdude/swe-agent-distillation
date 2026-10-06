"""Only the corrected entry sequencing and exact command/source substitutions."""
import copy
import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import launch_BASE_shared_host_MLP_cycle_ROOT_v1 as entry


class RootEntryCPU(unittest.TestCase):
    def fixture(self):
        old = str(Path(entry.parent.__file__).resolve())
        return {'source_sha256': {}, 'coordinator_command': ['/usr/bin/python3', old, '--coordinator'],
            'shared_gpu_builder_command': ['/CPU_fixture/python', old, '--build-packed'],
            'command': ['/usr/bin/env', 'CPU_fixture_env', '/usr/bin/python3', old, '--coordinator'],
            'diagnostic_runtime_profile': entry.parent._MLP_common.PROFILE, 'selected_original_calls': 144}

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_only_three_exact_entries_and_one_source_pin_change(self):
        old = self.fixture(); frozen = copy.deepcopy(old)
        with patch.object(entry, 'original_build', return_value=(old, {'CPU_fixture': True})) as build:
            result, payloads = entry.build('RESUMBASESHAREDMLP1')
        build.assert_called_once_with('RESUMBASESHAREDMLP1')
        target = str(Path(entry.__file__).resolve())
        for key in ('coordinator_command', 'shared_gpu_builder_command', 'command'):
            self.assertEqual(result[key], [target if value == str(Path(entry.parent.__file__).resolve()) else value
                for value in frozen[key]])
            result[key] = frozen[key]
        self.assertEqual(result.pop('source_sha256'), {str(Path(target).relative_to(entry.parent.ROOT)):
            hashlib.sha256(Path(target).read_bytes()).hexdigest()})
        frozen.pop('source_sha256'); self.assertEqual(result, frozen)
        self.assertEqual(payloads, {'CPU_fixture': True})

    def test_unexpected_entry_or_review_pin_refused(self):
        for duplicate in (False, True):
            manifest = self.fixture()
            manifest['coordinator_command'] = [] if not duplicate else manifest['coordinator_command'] * 2
            with patch.object(entry, 'original_build', return_value=(manifest, {})), self.assertRaises(RuntimeError):
                entry.build('CPU_fixture')
        manifest = self.fixture()
        manifest['source_sha256'][str(Path(entry.__file__).resolve().relative_to(entry.parent.ROOT))] = '0' * 64
        with patch.object(entry, 'original_build', return_value=(manifest, {})), self.assertRaises(RuntimeError):
            entry.build('CPU_fixture')

    def test_direct_script_calls_main_after_wrappers_and_timer_are_installed(self):
        events = []
        fake = SimpleNamespace(build=object(), build_packed=object(), ENTRY_STARTED=-1)
        def main():
            self.assertTrue(callable(fake.build))
            self.assertTrue(callable(fake.build_packed))
            self.assertEqual(fake.build.__globals__['parent'], fake)
            self.assertEqual(fake.ENTRY_STARTED, fake.build.__globals__['ROOT_MLP_ENTRY_STARTED'])
            events.append('complete_wrapper_installed_before_main')
        fake.main = main
        # The dependency is fake: real original parent main/build/preflight is never invoked.
        with patch.dict(sys.modules, {'launch_BASE_shared_host_MLP_cycle_parent_v1': fake}):
            runpy.run_path(entry.__file__, run_name='__main__')
        self.assertEqual(events, ['complete_wrapper_installed_before_main'])

    def test_outer_and_both_child_phases_refuse_unpublished_component_before_resources(self):
        parent, common = entry.parent, entry.parent._MLP_common
        manifest = self.fixture()
        manifest.update(MLP_caller_source_review=common.MLP_CALLER_REVIEW,
            actual_MLP_component_terminal={'path': str(common.COMPONENT / 'root_actual_natural_terminal_component_v1.json'), 'sha256': None},
            actual_MLP_component_lease_close={'path': str(common.COMPONENT / 'root_actual_exact_lease_closed_v1.json'), 'sha256': None})
        manifest['source_sha256'] = dict(common.check_link(common.MLP_CALLER_PACKET)['source_sha256'])
        with tempfile.TemporaryDirectory(prefix='CPU_fixture_MLP_entry_') as directory:
            path = Path(directory) / 'manifest.json'; path.write_text(json.dumps(manifest))
            phases = [
                ['--execute', '--packet', '/tmp/CPU_fixture_packet', '--packet-sha', 'e' * 64,
                    '--review', '/tmp/CPU_fixture_review', '--review-sha', 'f' * 64],
                ['--coordinator', '--manifest', str(path)],
                ['--build-packed', '--manifest', str(path)],
            ]
            for argv in phases:
                with self.subTest(phase=argv[0]), \
                        patch.object(sys, 'argv', ['CPU_fixture', *argv]), \
                        patch.object(entry, 'original_build', return_value=(copy.deepcopy(manifest), {})), \
                        patch.object(parent, 'build', parent.build), \
                        patch.object(parent, 'build_packed', parent.build_packed), \
                        patch.object(parent, 'ENTRY_STARTED', parent.ENTRY_STARTED), \
                        patch.object(parent, '_review_gate'), \
                        patch.object(parent.original.c, 'live_preflight', side_effect=AssertionError('No resources')) as live, \
                        patch.object(parent, 'wait_file', side_effect=AssertionError('No owner or FD reads')) as wait, \
                        patch.object(entry, 'original_build_packed', side_effect=AssertionError('No original GPU builder')) as packed, \
                        self.assertRaisesRegex(ValueError, 'published SHA256'):
                    entry.main()
                live.assert_not_called(); wait.assert_not_called(); packed.assert_not_called()


if __name__ == '__main__':
    unittest.main()
