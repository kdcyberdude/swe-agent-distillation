"""Check the exact native forward/import branches and paired stop boundary."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch
import run as driver

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'native_worker_class_v40'


class Tests(unittest.TestCase):
    def pair(self,root):
        b=dict(label=driver.LABEL,phase='codecache',output=str(root/'codecache'),cap=512,source_sha256={'same.py':'same'})
        a=dict(b,phase='forward',output=str(root/'forward'),paired_spec='second.json',paired_spec_sha256='second-sha',source_sha256={'same.py':'same','second.json':'second-sha'})
        return a,b

    def test_state_worker_and_all_native_dependencies_match_v40_bytes(self):
        for name in ('state_controller.py','inference_bench.py','inference_e2b_offline_batch_control.py','inference_e2b_native_identity.py','inference_e2b_native_state.py'):
            self.assertEqual((HERE/name).read_bytes(),(OLD/name).read_bytes())

    def test_forward_and_import_only_preserve_original_super_call(self):
        calls=[]
        class Worker:
            def load_model(self,*,load_dummy_weights=False):calls.append(load_dummy_weights)
        class Cache:
            @classmethod
            def load_by_key_path(cls):raise AssertionError('No loader call allowed')
        module=ModuleType('vllm.v1.worker.gpu_worker');module.Worker=Worker
        codecache=ModuleType('torch._inductor.codecache');codecache.PyCodeCache=Cache
        loader=importlib.util.spec_from_file_location('native_load_fixture',HERE/'native_worker.py')
        worker=importlib.util.module_from_spec(loader)
        with patch.dict('sys.modules',{'vllm.v1.worker.gpu_worker':module}):loader.loader.exec_module(worker)
        with patch.dict(os.environ,E2B_LOAD_MODE='forward'):
            first=worker.PassthroughWorker();first.load_model()
        self.assertFalse(hasattr(first,'_original_code_loader'))
        with patch.dict(os.environ,E2B_LOAD_MODE='codecache'),patch.dict('sys.modules',{'torch._inductor.codecache':codecache}):
            second=worker.PassthroughWorker();second.load_model()
        self.assertIs(second._original_code_loader,Cache.load_by_key_path.__func__)
        self.assertEqual(calls,[False,False])
        self.assertEqual(set(worker.PassthroughWorker.__dict__)-{'__module__','__doc__','__firstlineno__','__static_attributes__'}, {'load_model'})

    def test_pair_source_or_configuration_drift_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            a,b=self.pair(Path(directory)/'new');driver.validate_pair(a,b)
            for changed in (dict(b,cap=511),dict(b,phase='forward'),dict(b,source_sha256={'same.py':'different'})):
                with self.assertRaises(ValueError):driver.validate_pair(a,changed)

    def test_first_target_mismatch_stops_before_codecache_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'new';a,b=self.pair(root);calls=[]
            def completed(spec,*args):calls.append(spec['phase']);Path(spec['output']).mkdir(parents=True)
            with patch.object(driver.base,'read_spec',return_value=b),patch.object(driver.base,'outer',side_effect=completed),patch.object(driver,'validate_phase',side_effect=ValueError('original335 mismatch')):
                with self.assertRaisesRegex(ValueError,'original335'):driver.outer(a,Path('first.json'),'first-sha')
            self.assertEqual(calls,['forward']);self.assertFalse((root/'codecache').exists())
            self.assertEqual(json.loads((root/'failure.json').read_text())['completed_phases'],[])


if __name__=='__main__':unittest.main()
