"""Exact OMP4 gate repair plus unchanged effective constructor/lifetime fixtures."""
import os
import unittest
from unittest import mock
import test_native_CURRENT_assigned_six_preparation_parent_v1 as fixture
import launch_native_CURRENT_assigned_six_preparation_parent_v2 as parent
import native_CURRENT_assigned_six_preparation_parent_support_v2 as support


class CPU(fixture.CPU):
    def setUp(self):
        self.parent_binding = mock.patch.object(fixture, 'parent', parent); self.parent_binding.start()
        self.support_binding = mock.patch.object(fixture, 'support', support); self.support_binding.start()

    def tearDown(self):
        self.parent_binding.stop(); self.support_binding.stop(); super().tearDown()

    def test_real_full_resource_manifest_accepts_only_original_coordinator4(self):
        manifest, plan, hashes = self.manifest()
        with mock.patch.object(support, 'assigned_preparation_gate', return_value={'source_sha256': manifest['source_sha256']}), \
                mock.patch.object(support.component, 'original_inputs', return_value=(plan, manifest['assigned_preparation_assignments'], hashes)), \
                mock.patch.dict(os.environ, {**support.component.ENV, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}):
            self.assertEqual(support._validate_manifest(manifest, support.O / 'manifest.json'), (plan, hashes))
            self.assertEqual(support._validate_manifest(manifest, support.O / 'manifest.json', writer=True), (plan, hashes))
            with mock.patch.dict(os.environ, {'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}):
                with self.assertRaises(RuntimeError): support._validate_manifest(manifest, support.O / 'manifest.json')

    def test_only_thread_constant_changes_and_live_context_uses_V2_gate(self):
        old = getattr(support, '__source')
        self.assertEqual(support._validate_manifest.__code__.co_code, old._validate_manifest.__code__.co_code)
        self.assertEqual(support._validate_manifest.__code__.co_names, old._validate_manifest.__code__.co_names)
        expected = tuple('4' if value == '2' else value for value in old._validate_manifest.__code__.co_consts)
        self.assertEqual(support._validate_manifest.__code__.co_consts, expected)
        self.assertIs(support.prepared_backing.__wrapped__.__globals__, vars(support))
        self.assertIs(parent.support, support)
        self.assertIs(support.run_writer, old.run_writer)


if __name__ == '__main__': unittest.main()
