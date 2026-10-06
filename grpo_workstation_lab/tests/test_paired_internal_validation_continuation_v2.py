"""Dynamic budget, real saved recovery/build and original refusal checks."""
import ast
import copy
from pathlib import Path
import sys
import tempfile
import time
from types import FunctionType
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import launch_paired_internal_validation_continuation_parent_v2 as p
import paired_internal_validation_continuation_entry_v2 as entry
import paired_internal_validation_continuation_capture_v2 as capture

RECOVERY = {'path': str(p.v.RECOVERY_PATH),
    'sha256': '74fafca56b9a6c1f4159213c02acb607f9470d9389ad17c4e97f05e758891eae'}


class Checks(unittest.TestCase):
    def test_actual_recovered_saved_build_exact_remaining_and_budget(self):
        manifest = p.build(RECOVERY); original = p.v.old_manifest()
        self.assertEqual(manifest['policy_bindings'], original['policy_bindings'])
        self.assertEqual(manifest['remaining_attempt_indices'], [1, 3, 4, 5, 6, 7])
        self.assertEqual([row['seed'] for row in manifest['episodes']], [row['seed'] for row in original['episodes']])
        for row in manifest['episodes']: self.assertEqual(row['argv'][1], str(p.v.CAPTURE))
        manifest['actual_remaining_original_owner_windows'] = {name: {'remaining_seconds': remaining,
            'runtime_property_changed': False} for name, remaining in zip(('base', 'current', 'frozen'), (7500, 7300, 7189.7))}
        capped = p.cap_budget(manifest)
        self.assertEqual(capped['resource_request']['timeout_seconds'], 7069)
        self.assertEqual(capped['episode_timeout_seconds'], 2400)
        self.assertFalse(capped['actual_continuation_budget']['serving_lifetime_extension'])
        bad = copy.deepcopy(capped); bad['episodes'][1]['seed'] += 1
        with self.assertRaises(ValueError): p.v.manifest_gate(bad)
        bad = copy.deepcopy(capped); bad['resource_request']['timeout_seconds'] = 7070
        with self.assertRaises(ValueError): p.v.manifest_gate(bad)

    def test_owner_epoch_and_cap_before_and_after_resource_admission(self):
        owner = {'main_pid': 17, 'invocation_id': 'original', 'control_group': '/original'}
        props = {'ActiveState': 'active', 'MainPID': '17', 'InvocationID': 'original',
            'ControlGroup': '/original', 'RuntimeMaxUSec': '3h 20min', 'ActiveEnterTimestampMonotonic': '100000000'}
        self.assertEqual(p.owner_window(owner, props, 4900)['remaining_seconds'], 7200)
        with self.assertRaises(ValueError): p.owner_window(owner, {**props, 'InvocationID': 'new'}, 4900)
        with self.assertRaises(ValueError): p.owner_window(owner, {**props, 'RuntimeMaxUSec': '4h'}, 4900)
        statements = p._tree.body[0].body
        for index, node in enumerate(statements):
            if ast.unparse(node) == 'pins.update(bind_live(manifest))' or (isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) == "manifest['actual_remaining_original_owner_windows']"):
                self.assertEqual(ast.unparse(statements[index + 1]), 'cap_budget(manifest)')
        self.assertIs(capture.main.__globals__['v'], p.v)
        self.assertIs(entry.main.__globals__['v'], p.v)
        self.assertIs(entry.run_attempt.__code__, entry.original.run_attempt.__code__)

    def test_original_insufficient_budget_counts_failure_without_generation(self):
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            run = Path(directory) / 'attempt'; generated = []
            class FakeCleanup:
                def __call__(self, path): return {'reconciled': True}
            namespace = {**entry.run_attempt.__globals__, 'AttemptDockerCleanup': FakeCleanup,
                'run_bounded': lambda *args: generated.append(args)}
            attempt = FunctionType(entry.run_attempt.__code__, namespace)
            row = {'output_directory': str(run), 'attempt_index': 7, 'seed': 2026100601}
            result = attempt(row, {'episode_timeout_seconds': 2400}, time.monotonic() + 1)
            self.assertEqual(generated, []); self.assertEqual(result['status'], 'error')
            self.assertTrue(result['failure_counted']); self.assertTrue(result['Docker_cleanup_verified'])
            self.assertTrue((run / 'collection_attempt_result_v1.json').exists())
            self.assertEqual(result['rollout_index'], 7)


if __name__ == '__main__': unittest.main()
