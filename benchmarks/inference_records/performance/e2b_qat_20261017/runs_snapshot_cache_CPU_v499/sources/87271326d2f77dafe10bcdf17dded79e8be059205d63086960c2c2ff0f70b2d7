import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inference_adk_snapshot_cache as cache
from inference_adk_snapshot_copy_probe import inventory


class CacheTests(unittest.TestCase):
    def test_full_tree_verification_rejects_content_mode_link_path_and_alias_changes(self):
        for change in ('none', 'bytes', 'mode', 'link', 'extra', 'alias'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); (root/'file').write_text('native')
                (root/'link').symlink_to('file'); os.link(root/'file',root/'alias')
                metadata = dict(inventory=inventory(root),archive_files=['file','alias'])
                if change=='bytes': (root/'file').write_text('changed')
                elif change=='mode': (root/'file').chmod(0o600)
                elif change=='link': (root/'link').unlink(); (root/'link').symlink_to('other')
                elif change=='extra': (root/'extra').write_text('unexpected')
                elif change=='alias':
                    (root/'alias').unlink(); (root/'alias').write_text('native')
                    os.utime(root/'alias',ns=(metadata['inventory']['entries']['alias']['mtime_ns'],)*2)
                if change=='none': cache.verify_tree(root,metadata)
                else:
                    with self.assertRaises(ValueError): cache.verify_tree(root,metadata)

    def test_native_fallback_forwards_original_inputs_and_return_object(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/'manifest.json').write_text('{}')
            calls=[]; result=object()
            def original(*args,**kwargs): calls.append((args,kwargs)); return result
            runner=SimpleNamespace(extract_snapshot=original)
            harness=ModuleType('swegemma.harness'); harness.agent_runner=runner
            harness.container_setup=SimpleNamespace(ContainerSetupError=RuntimeError)
            package=ModuleType('swegemma'); package.__path__=[]
            with patch.dict(sys.modules,{'swegemma':package,'swegemma.harness':harness}), patch.object(cache,'verify',return_value=dict(entries={})):
                cache.install(root,root,root/'selection')
                manager=object(); snapshot=root/'unknown.tgz'; patch_path=root/'input.patch'
                self.assertIs(runner.extract_snapshot(manager,'sid',snapshot,patch_path=patch_path),result)
                self.assertEqual(calls,[((manager,'sid',snapshot),dict(patch_path=patch_path,base_snapshot_path=None))])
                with self.assertRaises(RuntimeError): cache.install(root,root,root/'selection')
