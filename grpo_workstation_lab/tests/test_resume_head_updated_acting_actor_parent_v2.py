"""Fresh namespaces share one immutable export reader and numeric actor source."""
import json
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters'), str(LAB / 'tests')]
import resume_head_updated_acting_actor_parent_v2 as actor
import test_resume_head_updated_acting_actor_parent_v1 as fixture


class UpdatedNamespaces(unittest.TestCase):
    def setUp(self):
        self.actor_patch = patch.object(fixture, 'actor', actor)
        self.actor_patch.start()
        actor.configure_namespace('RESUMHEADUPDATEDCPU1', 8038)
        fixture.UpdatedActorParentChecks.setUp(self)

    def tearDown(self):
        fixture.UpdatedActorParentChecks.tearDown(self)
        self.actor_patch.stop()

    def configure(self):
        return fixture.UpdatedActorParentChecks.configure(self)

    def test_two_actual_export_namespaces_rebind_ports_paths_and_worker_globals(self):
        self.configure(); first = actor.build()
        first_tmp = actor.TMP
        actor.configure_namespace('RESUMHEADUPDATEDCPU2', 8047)
        self.assertIsNone(actor.HEAD_CONTRACT)
        self.configure(); second = actor.build()
        for manifest, port in ((first, 8038), (second, 8047)):
            self.assertEqual(manifest['resource_request']['ports'], [port])
            self.assertEqual(manifest['resource_request']['timeout_seconds'], 12000)
            self.assertEqual(manifest['actor_argv'][manifest['actor_argv'].index('--port') + 1], str(port))
            self.assertEqual(manifest['current_head_capture']['policy_checkpoint'], self.checkpoint)
            self.assertEqual(manifest['actor_manifest_kind'], 'resum_native_current_head_updated_actor_v2')
            self.assertIn('resume_head_updated_acting_actor_parent_v2.py', manifest['command'][3])
            self.assertFalse(manifest['actual_GPU_resume_verified_by_this_CPU_parent'])
            self.assertTrue(all(actor.sha(actor.ROOT / name) == digest for name, digest in manifest['source_sha256'].items()))
        self.assertNotEqual(first_tmp, actor.TMP)
        self.assertIs(actor.worker.__globals__, actor.__dict__)
        self.assertIs(actor.verify_actual_export.__globals__, actor.__dict__)
        self.assertFalse(actor.OUT.exists()); self.assertFalse(actor.TMP.exists())

    def test_worker_accepts_only_exact_namespaced_manifest_and_immutable_export(self):
        self.configure(); manifest = actor.build()
        path = actor.OUT / 'manifest.json'
        original_load = actor.load
        def load(target):
            return manifest if target in (path, self.directory / 'manifest.json') else original_load(target)
        with patch.object(actor, 'configure_namespace'), patch.object(actor, 'load', side_effect=load), patch.object(actor, 'worker') as worker, \
            patch.object(sys, 'argv', ['parent', '--worker', '--manifest', str(path)]):
            actor.main(); worker.assert_called_once_with(path)
        with patch.object(actor, 'configure_namespace'), patch.object(actor, 'load', side_effect=load), patch.object(actor, 'worker') as worker, \
            patch.object(sys, 'argv', ['parent', '--worker', '--manifest', str(self.directory / 'manifest.json')]):
            with self.assertRaises(AssertionError): actor.main()
            worker.assert_not_called()

    def test_invalid_namespace_and_missing_real_export_refused_without_actions(self):
        for identity, port in (('RESUMHEADUPDATED../escape', 8038), ('other', 8038),
            ('RESUMHEADUPDATEDCPU1', 80), ('RESUMHEADUPDATEDCPU1', True)):
            with self.assertRaises(AssertionError): actor.configure_namespace(identity, port)
        actor.configure_namespace('RESUMHEADUPDATEDCPU1', 8038)
        self.assertIsNone(actor.source_template()['actual_export_identity'])
        with patch.object(actor.parent, 'launch') as launch, patch.object(sys, 'argv',
            ['parent', '--id', 'RESUMHEADUPDATEDCPU1', '--port', '8038', '--execute']):
            with self.assertRaisesRegex(AssertionError, 'Every real exported'): actor.main()
            launch.assert_not_called()

    def test_site_manifest_scope_requires_private_root_cgroup_source_and_env_paths(self):
        with patch.dict(os.environ, {}, clear=True):
            namespace = runpy.run_path(str(actor.SITE / 'sitecustomize.py'))
        scope = namespace['_updated_manifest_scope']
        root = actor.LAB / 'experiments' / actor.IDENT
        root.mkdir(mode=0o700)
        try:
            self.configure(); manifest = actor.build()
            path = root / 'manifest.json'; path.write_text(json.dumps(manifest))
            env = {'GRPO_LAB_CURRENT_HEAD_MANIFEST': str(path), 'INVOCATION_ID': 'CPU-namespace-test',
                'GRPO_LAB_V2_IMPORT_DIR': str(root / 'imports'), 'GRPO_LAB_CAPTURE_DIR': str(root / 'capture'),
                'GRPO_LAB_V2_RESIDENT_DIR': str(root / 'resident')}
            original = Path.read_text
            def read(target, *args, **kwargs):
                return '0::/' + actor.UNIT if target == Path('/proc/self/cgroup') else original(target, *args, **kwargs)
            with patch.object(Path, 'read_text', read), patch.dict(os.environ, env, clear=True):
                self.assertEqual(scope(), root)
                with patch.dict(os.environ, {'GRPO_LAB_CAPTURE_DIR': str(self.directory)}):
                    with self.assertRaises(AssertionError): scope()
                manifest['source_sha256'][str(Path(actor.__file__).relative_to(actor.ROOT))] = '0' * 64
                path.write_text(json.dumps(manifest))
                with self.assertRaises(AssertionError): scope()
        finally:
            (root / 'manifest.json').unlink(missing_ok=True); root.rmdir()


if __name__ == '__main__':
    unittest.main()
