"""CPU fresh base namespaces and the original worker/site activation boundaries."""
import ast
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
import resume_head_acting_actor_parent_v3 as actor


class BaseNamespaces(unittest.TestCase):
    def test_two_namespaces_preserve_numeric_base_current_head_and_resources(self):
        for identity, port in (('RESUMHEADBASECPUA', 8042), ('RESUMHEADBASECPUB', 8043)):
            actor.configure_namespace(identity, port); manifest = actor.build()
            baseline = actor._base_source_v3.actor_argv()
            baseline[baseline.index('--port') + 1] = str(port)
            self.assertEqual(manifest['actor_argv'], baseline)
            request = manifest['resource_request']
            self.assertEqual((request['physical_gpu_indices'], request['ports'], request['timeout_seconds'],
                request['host_ram_peak_gib_estimate'], request['cpu_threads']), ([0, 1, 5], [port], 12000, 64, 8))
            self.assertEqual(manifest['current_head_capture'], actor._base_source_v3.HEAD_CONTRACT)
            self.assertTrue(manifest['scheduler_finish_wrapper_enabled'])
            self.assertFalse(manifest['optimizer_admission'])
            self.assertIs(actor.worker.__globals__, actor.__dict__)
            self.assertTrue(all(actor.sha(actor.ROOT / name) == digest for name, digest in manifest['source_sha256'].items()))
            self.assertFalse(actor.OUT.exists()); self.assertFalse(actor.TMP.exists())

    def test_original_worker_sets_exact_head_manifest_gpu_and_fresh_TMP(self):
        actor.configure_namespace('RESUMHEADBASECPUWORKER' + str(os.getpid()), 8042)
        manifest = actor.build(); actor.OUT.mkdir(mode=0o700)
        path = actor.OUT / 'manifest.json'; path.write_text(json.dumps(manifest))
        original = Path.read_text
        def read(target, *args, **kwargs):
            return '0::/' + actor.UNIT if target == Path('/proc/self/cgroup') else original(target, *args, **kwargs)
        try:
            with patch.object(Path, 'read_text', read), patch.object(os, 'execvpe') as execute, \
                patch.dict(os.environ, {'INVOCATION_ID': 'CPU-base-worker', 'GRPO_LAB_CURRENT_HEAD_MANIFEST': '/unrelated'}):
                actor.worker(path)
                args = execute.call_args.args
                self.assertEqual(args[1], manifest['actor_argv'])
                env = args[2]
                self.assertEqual(env['GRPO_LAB_CURRENT_HEAD_MANIFEST'], str(path))
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0,1,5')
                self.assertEqual(env['TMPDIR'], str(actor.TMP))
                self.assertEqual(env['GRPO_LAB_CAPTURE_DIR'], str(actor.OUT / 'capture'))
            self.assertEqual(actor.load(actor.OUT / 'server_config.json')['adapter_state'], 'none_loaded')
        finally:
            if actor.TMP.exists(): shutil.rmtree(actor.TMP)
            shutil.rmtree(actor.OUT)

    def test_site_binds_actual_manifest_cgroup_source_and_head_finish_order(self):
        actor.configure_namespace('RESUMHEADBASECPUSITE' + str(os.getpid()), 8042)
        with patch.dict(os.environ, {}, clear=True):
            namespace = runpy.run_path(str(actor.SITE / 'sitecustomize.py'))
        code = ast.unparse(namespace['tree'])
        self.assertLess(code.index('hook.ResidentGuardError = bounded.ResidentGuardError'), code.index('install_current_head()'))
        self.assertLess(code.index('install_current_head()'), code.index('install_scheduler_finish()'))
        actor.OUT.mkdir(mode=0o700)
        manifest = actor.build(); path = actor.OUT / 'manifest.json'; path.write_text(json.dumps(manifest))
        original = Path.read_text
        def read(target, *args, **kwargs):
            return '0::/' + actor.UNIT if target == Path('/proc/self/cgroup') else original(target, *args, **kwargs)
        env = {'GRPO_LAB_CURRENT_HEAD_MANIFEST': str(path), 'INVOCATION_ID': 'CPU-base-site',
            'GRPO_LAB_CAPTURE_DIR': str(actor.OUT / 'capture'), 'GRPO_LAB_V2_IMPORT_DIR': str(actor.OUT / 'imports'),
            'GRPO_LAB_V2_RESIDENT_DIR': str(actor.OUT / 'resident')}
        try:
            with patch.object(Path, 'read_text', read), patch.dict(os.environ, env, clear=True):
                self.assertEqual(namespace['_base_manifest_scope'](), actor.OUT)
                with patch.dict(os.environ, {'GRPO_LAB_CAPTURE_DIR': '/other'}):
                    with self.assertRaises(AssertionError): namespace['_base_manifest_scope']()
                manifest['source_sha256'][str(Path(actor.__file__).relative_to(actor.ROOT))] = '0' * 64
                path.write_text(json.dumps(manifest))
                with self.assertRaises(AssertionError): namespace['_base_manifest_scope']()
        finally:
            shutil.rmtree(actor.OUT)

    def test_unsafe_ids_and_ports_refused(self):
        for identity, port in (('RESUMHEADBASE../other', 8042), ('RESUMHEADACTING5090V2', 8042),
            ('RESUMHEADBASEBOOT3', 65536), ('RESUMHEADBASEBOOT3', True)):
            with self.assertRaises(AssertionError): actor.configure_namespace(identity, port)


if __name__ == '__main__':
    unittest.main()
