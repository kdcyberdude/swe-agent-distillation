"""Pure CPU fresh frozen namespaces, exact numeric reuse and worker environment."""
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import resume_frozen_compactor_actor_parent_v1 as actor


class FrozenNamespaces(unittest.TestCase):
    def test_two_namespaces_preserve_numeric_model_and_resource_bounds(self):
        for identity, port in (('RESUMFROZENCPUA', 8040), ('RESUMFROZENCPUB', 8041)):
            actor.configure_namespace(identity, port); manifest = actor.build()
            baseline = actor._frozen_source_v1.actor_argv()
            baseline[baseline.index('--port') + 1] = str(port)
            self.assertEqual(manifest['actor_argv'], baseline)
            request = manifest['resource_request']
            self.assertEqual((request['physical_gpu_indices'], request['ports'], request['timeout_seconds'],
                request['host_ram_peak_gib_estimate'], request['cpu_threads']), ([2, 3, 4], [port], 12000, 64, 8))
            self.assertFalse(manifest['current_head_capture_enabled'])
            self.assertNotIn('current_head_capture', manifest)
            self.assertIs(actor.worker.__globals__, actor.__dict__)
            self.assertTrue(all(actor.sha(actor.ROOT / name) == digest for name, digest in manifest['source_sha256'].items()))
            self.assertFalse(actor.OUT.exists()); self.assertFalse(actor.TMP.exists())

    def test_original_worker_sets_exact_manifest_and_cleans_unrelated_head_environment(self):
        actor.configure_namespace('RESUMFROZENCPUWORKER' + str(os.getpid()), 8040)
        manifest = actor.build(); actor.OUT.mkdir(mode=0o700)
        path = actor.OUT / 'manifest.json'; path.write_text(json.dumps(manifest))
        original = Path.read_text
        def read(target, *args, **kwargs):
            return '0::/' + actor.UNIT if target == Path('/proc/self/cgroup') else original(target, *args, **kwargs)
        try:
            with patch.object(Path, 'read_text', read), patch.object(os, 'execvpe') as execute, \
                patch.dict(os.environ, {'INVOCATION_ID': 'CPU-frozen-worker', 'GRPO_LAB_CURRENT_HEAD_MANIFEST': '/unrelated'}):
                actor.worker(path)
                args = execute.call_args.args
                self.assertEqual(args[1], manifest['actor_argv'])
                env = args[2]
                self.assertEqual(env['GRPO_LAB_FROZEN_COMPACTOR_MANIFEST'], str(path))
                self.assertNotIn('GRPO_LAB_CURRENT_HEAD_MANIFEST', env)
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '2,3,4')
                self.assertEqual(env['TMPDIR'], str(actor.TMP))
                self.assertEqual(env['GRPO_LAB_CAPTURE_DIR'], str(actor.OUT / 'capture'))
            self.assertEqual(actor.load(actor.OUT / 'server_config.json')['adapter_state'], 'none_loaded')
        finally:
            if actor.TMP.exists(): shutil.rmtree(actor.TMP)
            shutil.rmtree(actor.OUT)

    def test_site_scopes_root_cgroup_source_and_never_installs_current_head(self):
        actor.configure_namespace('RESUMFROZENCPUSITE' + str(os.getpid()), 8040)
        with patch.dict(os.environ, {}, clear=True):
            namespace = runpy.run_path(str(actor.SITE / 'sitecustomize.py'))
        self.assertNotIn('native_current_head_', __import__('ast').unparse(namespace['tree']))
        actor.OUT.mkdir(mode=0o700)
        manifest = actor.build(); path = actor.OUT / 'manifest.json'; path.write_text(json.dumps(manifest))
        original = Path.read_text
        def read(target, *args, **kwargs):
            return '0::/' + actor.UNIT if target == Path('/proc/self/cgroup') else original(target, *args, **kwargs)
        env = {'GRPO_LAB_FROZEN_COMPACTOR_MANIFEST': str(path), 'INVOCATION_ID': 'CPU-frozen-site',
            'GRPO_LAB_CAPTURE_DIR': str(actor.OUT / 'capture'), 'GRPO_LAB_V2_IMPORT_DIR': str(actor.OUT / 'imports'),
            'GRPO_LAB_V2_RESIDENT_DIR': str(actor.OUT / 'resident')}
        try:
            with patch.object(Path, 'read_text', read), patch.dict(os.environ, env, clear=True):
                self.assertEqual(namespace['_frozen_manifest_scope'](), actor.OUT)
                with patch.dict(os.environ, {'GRPO_LAB_CAPTURE_DIR': '/other'}):
                    with self.assertRaises(AssertionError): namespace['_frozen_manifest_scope']()
                manifest['source_sha256'][str(Path(actor.__file__).relative_to(actor.ROOT))] = '0' * 64
                path.write_text(json.dumps(manifest))
                with self.assertRaises(AssertionError): namespace['_frozen_manifest_scope']()
        finally:
            shutil.rmtree(actor.OUT)

    def test_unsafe_ids_or_ports_refused(self):
        for identity, port in (('RESUMFROZEN../other', 8040), ('RESUMHEADUPDATEDP1', 8040),
            ('RESUMFROZENP1', 65536), ('RESUMFROZENP1', True)):
            with self.assertRaises(AssertionError): actor.configure_namespace(identity, port)


if __name__ == '__main__':
    unittest.main()
