"""Real generated service environment into actual pre-Torch manifest predicate."""
import copy
import os
from pathlib import Path
import subprocess
import sys
from types import FunctionType
import unittest
from unittest import mock
import test_native_CURRENT_assigned_six_preparation_parent_v1 as fixture
import launch_native_CURRENT_assigned_six_preparation_parent_v3 as parent
import native_CURRENT_assigned_six_preparation_parent_support_v3 as support


class CPU(unittest.TestCase):
    def generated(self):
        rows = []; build = parent.build
        def record(args):
            result = build(args); rows.append(result); return result
        with mock.patch.object(fixture, 'parent', parent), mock.patch.object(fixture, 'support', support), \
                mock.patch.object(parent, 'build', side_effect=record):
            fixture.CPU().test_inherited_complete_build_uses_exact_new_child_and_CPU_runtime()
        self.assertEqual(len(rows), 1)
        return rows[0][0]

    def test_REAL_generated_ENV_accepts_coordinator_and_writer_and_each_missing_key_refuses(self):
        manifest = self.generated(); environment = parent.validate_command_environment(manifest['command'])
        # The constructor fixture mocks the immutable native-state pin gate;
        # restore only its original small plan reference for the real predicate.
        manifest['shared_backing_plan'] = support.leaf.PLAN_REF
        plan, assignments, hashes = support.component.original_inputs()
        with mock.patch.object(support, 'assigned_preparation_gate', return_value={'source_sha256': manifest['source_sha256']}), \
                mock.patch.object(support.component, 'original_inputs', return_value=(plan, assignments, hashes)), \
                mock.patch.dict(os.environ, environment, clear=True):
            for writer in (False, True):
                self.assertEqual(support._validate_manifest(manifest, support.O / 'manifest.json', writer=writer), (plan, hashes))
            for key in support.component.ENV:
                bad_command = [word for word in manifest['command'] if not word.startswith(key + '=')]
                with self.assertRaises(RuntimeError): parent.validate_command_environment(bad_command)
                if key == 'PYTHONPATH': continue  # Command guard enforces path; original runtime predicate permits import path composition.
                missing = {name: value for name, value in environment.items() if name != key}
                with mock.patch.dict(os.environ, missing, clear=True):
                    for writer in (False, True):
                        with self.assertRaises(RuntimeError): support._validate_manifest(manifest, support.O / 'manifest.json', writer=writer)
        original_failure = [word for word in manifest['command'] if not word.startswith('PYTHONDONTWRITEBYTECODE=')]
        with self.assertRaises(RuntimeError): parent.validate_command_environment(original_failure)

    def test_new_namespace_rebinds_every_transitive_support_gate_without_changing_math(self):
        self.assertEqual(support.IDENT, 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2')
        self.assertEqual(support.PACKET.name, 'native_CURRENT_assigned_six_preparation_parent_v2_CPU_preparation.json')
        self.assertEqual(parent.IDENTITIES, {'candidate': (support.IDENT, 29855)})
        for name in ('assigned_preparation_gate', '_source_pins', '_validate_manifest', '_runtime_owner',
                'writer_gate', 'run_writer', '_require_rows'):
            self.assertIs(getattr(support, name).__globals__, vars(support), name)
        self.assertIs(support.prepared_backing.__wrapped__.__globals__, vars(support))
        self.assertEqual(support._gate_namespace['IDENT'], support.IDENT)
        self.assertEqual(support._gate_namespace['O'], support.O)
        self.assertIn('native_CURRENT_assigned_six_preparation_runtime_v2', parent._original_cpu_ready.__code__.co_names)
        self.assertTrue(any('adapters/native_CURRENT_assigned_six_preparation_update_v2.py' in value.__code__.co_consts
            for value in vars(parent).values() if isinstance(value, FunctionType) and value.__globals__ is vars(parent)))
        old = getattr(support, '__source')
        self.assertEqual(support._validate_manifest.__code__, old._validate_manifest.__code__)
        self.assertEqual(support.prepared_backing.__wrapped__.__code__, old.prepared_backing.__wrapped__.__code__)

    def test_original_ID_and_GPU6_refuse_before_proof_FD_or_CUDA(self):
        manifest = self.generated()
        with mock.patch.object(support, 'assigned_preparation_gate', side_effect=AssertionError('oldID source gate reached')):
            bad = copy.deepcopy(manifest); bad['id'] = 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP1'
            with self.assertRaises(RuntimeError): support._validate_manifest(bad, support.O / 'manifest.json')
        with mock.patch.object(support.c, 'load', side_effect=AssertionError('GPU6 manifest read')):
            with self.assertRaises(RuntimeError): support.writer_gate(support.O / 'manifest.json', 6)

    def test_actual_direct_main_new_ID_default_is_held_without_Torch_or_action(self):
        result = subprocess.run(['/usr/bin/python3', str(Path(parent.__file__).resolve()), '--controlled-arm',
            'candidate', '--id', support.IDENT], cwd=fixture.LAB / 'orchestration', capture_output=True, text=True,
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': ''}, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        row = fixture.json.loads(result.stdout)
        self.assertFalse(row['launch_admitted']); self.assertEqual(row['GPU_actions'], 0)

    def tearDown(self): self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
