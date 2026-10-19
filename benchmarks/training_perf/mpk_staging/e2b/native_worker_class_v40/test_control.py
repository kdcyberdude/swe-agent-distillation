"""Preserve the original state-control worker and first-phase stopping gate."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import run as driver

HERE=Path(__file__).resolve().parent
ORIGINAL=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_native_state_control_v2/inputs')


class Tests(unittest.TestCase):
    def pair(self,root):
        b=dict(label=driver.LABEL,phase='passthrough',output=str(root/'passthrough'),cap=512,source_sha256={'same.py':'same'})
        a=dict(b,phase='auto',output=str(root/'auto'),paired_spec='second.json',paired_spec_sha256='second-sha',source_sha256={'same.py':'same','second.json':'second-sha'})
        return a,b

    def test_original_worker_is_identical_after_removing_only_class_selection_branch(self):
        def worker(path):return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='worker')
        old=worker(ORIGINAL/'inference_e2b_state_control.py');new=worker(HERE/'state_controller.py')
        added=[n for n in new.body if isinstance(n,ast.If) and 'E2B_NATIVE_CLASS_MODE' in ast.unparse(n.test)]
        self.assertEqual(len(added),1)
        self.assertEqual(ast.unparse(added[0].body[0]),"config['worker_cls'] = 'native_worker.PassthroughWorker'")
        new.body=[n for n in new.body if n not in added]
        self.assertEqual(ast.dump(old),ast.dump(new))
        for name in ('inference_bench.py','inference_e2b_offline_batch_control.py','inference_e2b_native_identity.py','inference_e2b_native_state.py'):
            self.assertEqual((ORIGINAL/name).read_bytes(),(HERE/name).read_bytes())

    def test_passthrough_class_has_no_methods_or_allocation_initialization(self):
        tree=ast.parse((HERE/'native_worker.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
        self.assertEqual(len(cls.body),1);self.assertIsInstance(cls.body[0],ast.Pass)
        self.assertEqual([ast.unparse(x) for x in cls.bases],['Worker'])

    def test_pair_source_or_configuration_drift_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            a,b=self.pair(Path(directory)/'new');driver.validate_pair(a,b)
            for changed in (dict(b,cap=511),dict(b,phase='auto'),dict(b,source_sha256={'same.py':'different'})):
                with self.assertRaises(ValueError):driver.validate_pair(a,changed)

    def test_first_target_mismatch_stops_before_passthrough_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'new';a,b=self.pair(root);calls=[]
            def completed(spec,*args):
                calls.append(spec['phase']);Path(spec['output']).mkdir(parents=True)
            with patch.object(driver.base,'read_spec',return_value=b),patch.object(driver.base,'outer',side_effect=completed),patch.object(driver,'validate_phase',side_effect=ValueError('original335 mismatch')):
                with self.assertRaisesRegex(ValueError,'original335'):driver.outer(a,Path('first.json'),'first-sha')
            self.assertEqual(calls,['auto']);self.assertFalse((root/'passthrough').exists())
            self.assertEqual(json.loads((root/'failure.json').read_text())['completed_phases'],[])


if __name__=='__main__':unittest.main()
